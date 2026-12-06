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


def overlap_cost_volume(features,lags,radius):
    """Zero-mean NCC on the true horizontal overlap for each row lag/shift.

    Means are removed separately per channel. Energies are pooled across channels
    before normalizing; this differs from averaging per-channel cosine scores.
    FFT supplies cross-products, prefix sums supply overlap means and variances.
    """
    f=features.float()-features.float().mean(3,keepdim=True)
    _,_,rows,width=f.shape
    if not 0<radius<width-1:
        raise ValueError("Overlap NCC needs 0 < radius < width-1")
    n=1<<(2*width-1).bit_length()
    fourier=torch.fft.rfft(f,n=n,dim=3)
    sums=F.pad(f.cumsum(3),(1,0))
    squares=F.pad(f.square().cumsum(3),(1,0))
    shifts=torch.arange(-radius,radius+1,device=f.device)
    lo=(-shifts).clamp_min(0);hi=width-shifts.clamp_min(0)
    count=(hi-lo).to(f.dtype)
    volumes=[]
    for lag in lags:
        if not 0<lag<rows:
            raise ValueError("Row lag must be between zero and image height")
        cross=torch.fft.irfft((fourier[:,:,:rows-lag]*fourier[:,:,lag:].conj()).sum(1),n=n,dim=2)
        cross=cross.index_select(2,(-shifts)%n)
        a=sums[:,:,:rows-lag];b=sums[:,:,lag:]
        aa=squares[:,:,:rows-lag];bb=squares[:,:,lag:]
        sa=a[...,hi]-a[...,lo];sb=b[...,hi+shifts]-b[...,lo+shifts]
        va=(aa[...,hi]-aa[...,lo]-sa.square()/count).sum(1).clamp_min(0)
        vb=(bb[...,hi+shifts]-bb[...,lo+shifts]-sb.square()/count).sum(1).clamp_min(0)
        numerator=cross-(sa*sb/count).sum(1)
        valid=(va>1e-6)&(vb>1e-6)
        correlation=torch.where(valid,numerator/(va*vb).clamp_min(1e-12).sqrt(),0.).clamp(-1,1)
        volumes.append(F.pad(correlation.transpose(1,2),(lag//2,lag-lag//2)))
    return torch.cat(volumes,1)


class RowHead(nn.Module):
    def __init__(self,inputs,channels,dilations=(1,2,4,8,16,32)):
        super().__init__()
        layers=[nn.Conv1d(inputs,channels,3,padding=1),nn.GroupNorm(8,channels),nn.GELU()]
        for dilation in dilations:
            layers.extend((nn.Conv1d(channels,channels,3,padding=dilation,dilation=dilation),
                           nn.GroupNorm(8,channels),nn.GELU()))
        self.body=nn.Sequential(*layers)
        self.out=nn.Conv1d(channels,1,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,x):
        return self.out(self.body(x)).squeeze(1)


class AffineResidualHead(nn.Module):
    """Separate a global linear displacement from a short-convolution residual."""
    def __init__(self,inputs,channels):
        super().__init__()
        self.local=RowHead(inputs,channels,dilations=(1,2,4,8))
        self.affine=nn.Sequential(nn.Conv1d(inputs,channels,1),nn.GELU(),
                                  nn.AdaptiveAvgPool1d(1),nn.Conv1d(channels,1,1))
        nn.init.zeros_(self.affine[-1].weight)
        nn.init.zeros_(self.affine[-1].bias)

    def forward(self,x):
        residual=self.local(x).float()
        coordinate=torch.linspace(-.5,.5,residual.shape[1],device=x.device)[None,:]
        residual=residual-residual.mean(1,keepdim=True)
        coefficient=(residual*coordinate).sum(1,keepdim=True)/coordinate.square().sum()
        residual=residual-coefficient*coordinate
        return residual+self.affine(x).flatten(1).float()*coordinate


class FeatureStyleMix(nn.Module):
    """MixStyle equations (Zhou et al., ICLR 2021), spatial layout unchanged.

    Independently implemented; torch RNG is captured by existing checkpoints.
    Float32 statistics avoid overflowing height-map features under CUDA AMP.
    """
    def __init__(self,p=.5,alpha=.1):
        super().__init__()
        if not 0<=p<=1 or alpha<=0:
            raise ValueError("MixStyle needs p in [0,1] and alpha > 0")
        self.p,self.alpha=p,alpha

    def forward(self,x):
        if not self.training or self.p==0 or x.shape[0]<2:
            return x
        if torch.rand((),device=x.device)>=self.p:
            return x
        f=x.float()
        mean=f.mean((2,3),keepdim=True).detach()
        std=(f.var((2,3),keepdim=True,unbiased=False)+1e-6).sqrt().detach()
        alpha=f.new_tensor(self.alpha)
        weight=torch.distributions.Beta(alpha,alpha).sample((len(x),1,1,1))
        permutation=torch.randperm(len(x),device=x.device)
        mixed_mean=weight*mean+(1-weight)*mean[permutation]
        mixed_std=weight*std+(1-weight)*std[permutation]
        return (((f-mean)/std)*mixed_std+mixed_mean).to(x.dtype)


class DriftCorrector(nn.Module):
    def __init__(self,channels=24,head_channels=64,search_radius=8,encoder="context",matching="learned",
                 correlation_normalization="legacy",mixstyle_probability=0.,mixstyle_alpha=.1,
                 lag_schedule="original",feature_scales=(1,1,1),head_mode="original"):
        super().__init__()
        if channels%8 or head_channels%8 or encoder not in ("row","context") or matching not in ("learned","hybrid","gated"):
            raise ValueError("channels must be multiples of 8; encoder is row or context")
        self.config=dict(channels=channels,head_channels=head_channels,
                         search_radius=search_radius,encoder=encoder)
        # Keep legacy model_config/state_dict compatible with the completed baseline.
        self.matching=matching
        if matching!="learned":
            self.config["matching"]=matching
        if correlation_normalization not in ("legacy","row","overlap"):
            raise ValueError("correlation_normalization must be legacy, row or overlap")
        self.correlation_normalization=correlation_normalization
        if correlation_normalization!="legacy":
            self.config["correlation_normalization"]=correlation_normalization
        if lag_schedule not in ("original","dense") or head_mode not in ("original","local","affine_residual"):
            raise ValueError("Invalid lag schedule or head mode")
        if len(feature_scales)!=3 or any(type(s) is not int or s<1 for s in feature_scales):
            raise ValueError("feature_scales must have three positive integer entries")
        self.feature_scales=tuple(feature_scales)
        if self.feature_scales!=(1,1,1):self.config["feature_scales"]=list(self.feature_scales)
        if lag_schedule!="original":self.config["lag_schedule"]=lag_schedule
        if head_mode!="original":self.config["head_mode"]=head_mode
        self.style_mix=FeatureStyleMix(mixstyle_probability,mixstyle_alpha)
        if mixstyle_probability:
            self.config.update(mixstyle_probability=mixstyle_probability,mixstyle_alpha=mixstyle_alpha)
        layers=[]
        for i,dilation in enumerate((1,2,4)):
            kernel=(3,5) if encoder=="context" else (1,5)
            layers.extend((nn.Conv2d(3 if i==0 else channels,channels,kernel,
                           padding=(kernel[0]//2,2*dilation),dilation=(1,dilation)),
                           nn.GroupNorm(8,channels),nn.GELU()))
        self.encoder=nn.Sequential(*layers)
        self.lags=((1,2,4),(1,2,4,8,16,32),(1,2,4,8,16,32))
        if lag_schedule=="dense":self.lags=((1,2,3,4),(1,2,3,4,6,8,12,16,24,32),(1,2,3,4,6,8,12,16,24,32))
        self.radius=search_radius
        multiplier=2 if matching=="hybrid" else 1
        def build_head(inputs):
            if head_mode=="affine_residual":return AffineResidualHead(inputs,head_channels)
            if head_mode=="local":return RowHead(inputs,head_channels,dilations=(1,2,4,8))
            return RowHead(inputs,head_channels)
        self.heads=nn.ModuleList([build_head(multiplier*len(ks)*(2*search_radius+1)) for ks in self.lags])
        if matching=="gated":
            self.fixed_gates=nn.ParameterList([nn.Parameter(torch.full((len(ks),),-2.1972246)) for ks in self.lags])

    def forward(self,raw):
        if raw.ndim!=4 or raw.shape[1]!=1:
            raise ValueError("Expected (batch,1,rows,cols) height maps")
        feat=input_channels(raw)
        for i,layer in enumerate(self.encoder):
            feat=layer(feat)
            if i==2:  # after first conv/norm/activation; preserve legacy state keys
                feat=self.style_mix(feat)
        fixed=fixed_descriptors(raw) if self.matching in ("hybrid","gated") else None
        dx=torch.zeros(raw.shape[0],raw.shape[2],device=raw.device)
        estimates=[]
        for stage,(head,lags,scale) in enumerate(zip(self.heads,self.lags,self.feature_scales)):
            stage_feat=feat if scale==1 else F.avg_pool2d(feat,(1,scale),stride=(1,scale))
            aligned=warp_rows(stage_feat,dx/scale)
            if fixed is None:
                volume=(overlap_cost_volume(aligned,lags,self.radius) if self.correlation_normalization=="overlap"
                        else cost_volume(aligned,lags,self.radius,self.correlation_normalization))
            else:
                fixed_feat=fixed if scale==1 else F.avg_pool2d(fixed,(1,scale),stride=(1,scale))
                learned=cost_volume(aligned,lags,self.radius,"row")
                physical=cost_volume(warp_rows(fixed_feat,dx/scale),lags,self.radius,"row")
                if self.matching=="hybrid":volume=torch.cat((learned,physical),1)
                else:
                    gate=self.fixed_gates[stage].sigmoid().repeat_interleave(2*self.radius+1)[None,:,None]
                    volume=(1-gate)*learned+gate*physical
            dx=dx+head(volume).float()*scale
            dx=dx-dx.mean(1,keepdim=True)  # fix only global horizontal translation
            estimates.append(dx)
        return estimates
