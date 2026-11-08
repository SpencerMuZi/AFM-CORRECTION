"""Three-stage row-displacement regressor, inspired by the supplied DriftNet.

The optional context encoder adds 2-D context. Neither mode outputs image
pixels or subtracts per-row height means from the corrected height map.
"""
import torch
from torch import nn
from torch.nn import functional as F


def warp_rows(image, dx):
    """Differentiable correction: out[b,c,y,x] = image[b,c,y,x+dx[b,y]]."""
    image,dx=image.float(),dx.float()
    b,_,h,w=image.shape
    x=torch.arange(w,device=image.device,dtype=image.dtype)[None,None,:]
    y=torch.linspace(-1,1,h,device=image.device,dtype=image.dtype)[None,:,None].expand(b,h,w)
    gx=(x+dx[:,:,None]).expand(b,h,w)/(w-1)*2-1
    return F.grid_sample(image,torch.stack((gx,y),dim=-1),align_corners=True,
                         mode="bilinear",padding_mode="border")


def input_channels(raw):
    scale=raw.flatten(1).std(1).clamp_min(1.)[:,None,None,None]
    global_height=(raw-raw.mean((2,3),keepdim=True))/scale
    row_height=(raw-raw.mean(3,keepdim=True))/scale
    gx=F.pad(raw[:,:,:,1:]-raw[:,:,:,:-1],(0,1))/scale
    return torch.cat((global_height,row_height,gx),1)


def cost_volume(features,lags,radius,normalization="legacy"):
    # Keep FFT in float32 even when the convolutional encoder uses CUDA AMP.
    if normalization=="row":
        f=features.float()-features.float().mean(3,keepdim=True)
        f=F.normalize(f,dim=3,eps=1e-6)
    else:
        f=F.normalize(features.float(),dim=1)
    _,channels,rows,width=f.shape
    n=1<<(2*width-1).bit_length()
    fourier=torch.fft.rfft(f,n=n,dim=3)
    volumes=[]
    for lag in lags:
        if lag>=rows:
            raise ValueError(f"row lag {lag} exceeds image height {rows}")
        prod=(fourier[:,:,:rows-lag]*fourier[:,:,lag:].conj()).sum(1)
        divisor=channels if normalization=="row" else channels*width
        correlation=torch.fft.irfft(prod,n=n,dim=2)/divisor
        volume=torch.cat((correlation[:,:,-radius:],correlation[:,:,:radius+1]),2)
        volume=volume.flip(2).transpose(1,2)
        volumes.append(F.pad(volume,(lag//2,lag-lag//2)))
    return torch.cat(volumes,1)


def fixed_descriptors(raw):
    """Multi-scale horizontal derivatives, independent of learned morphology priors."""
    raw=raw.float()
    descriptors=[]
    for width in (1,5,15):
        smooth=raw if width==1 else F.avg_pool2d(
            F.pad(raw,(width//2,width//2,0,0),mode="replicate"),(1,width),stride=1)
        descriptors.append(F.pad(smooth[:,:,:,1:]-smooth[:,:,:,:-1],(0,1)))
    return torch.cat(descriptors,1)


class RowHead(nn.Module):
    def __init__(self,inputs,channels):
        super().__init__()
        layers=[nn.Conv1d(inputs,channels,3,padding=1),nn.GroupNorm(8,channels),nn.GELU()]
        for dilation in (1,2,4,8,16,32):
            layers.extend((nn.Conv1d(channels,channels,3,padding=dilation,dilation=dilation),
                           nn.GroupNorm(8,channels),nn.GELU()))
        self.body=nn.Sequential(*layers)
        self.out=nn.Conv1d(channels,1,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,x):
        return self.out(self.body(x)).squeeze(1)


class DriftCorrector(nn.Module):
    def __init__(self,channels=24,head_channels=64,search_radius=8,encoder="context",matching="learned"):
        super().__init__()
        if channels%8 or head_channels%8 or encoder not in ("row","context") or matching not in ("learned","hybrid"):
            raise ValueError("channels must be multiples of 8; encoder is row or context")
        self.config=dict(channels=channels,head_channels=head_channels,
                         search_radius=search_radius,encoder=encoder)
        # Keep legacy model_config/state_dict compatible with the completed baseline.
        self.matching=matching
        if matching!="learned":
            self.config["matching"]=matching
        layers=[]
        for i,dilation in enumerate((1,2,4)):
            kernel=(3,5) if encoder=="context" else (1,5)
            layers.extend((nn.Conv2d(3 if i==0 else channels,channels,kernel,
                           padding=(kernel[0]//2,2*dilation),dilation=(1,dilation)),
                           nn.GroupNorm(8,channels),nn.GELU()))
        self.encoder=nn.Sequential(*layers)
        self.lags=((1,2,4),(1,2,4,8,16,32),(1,2,4,8,16,32))
        self.radius=search_radius
        multiplier=2 if matching=="hybrid" else 1
        self.heads=nn.ModuleList([RowHead(multiplier*len(ks)*(2*search_radius+1),head_channels) for ks in self.lags])

    def forward(self,raw):
        if raw.ndim!=4 or raw.shape[1]!=1:
            raise ValueError("Expected (batch,1,rows,cols) height maps")
        feat=self.encoder(input_channels(raw))
        fixed=fixed_descriptors(raw) if self.matching=="hybrid" else None
        dx=torch.zeros(raw.shape[0],raw.shape[2],device=raw.device)
        estimates=[]
        for head,lags in zip(self.heads,self.lags):
            aligned=warp_rows(feat,dx)
            if fixed is None:
                volume=cost_volume(aligned,lags,self.radius)
            else:
                volume=torch.cat((cost_volume(aligned,lags,self.radius,"row"),
                                  cost_volume(warp_rows(fixed,dx),lags,self.radius,"row")),1)
            dx=dx+head(volume).float()
            dx=dx-dx.mean(1,keepdim=True)  # fix only global horizontal translation
            estimates.append(dx)
        return estimates
