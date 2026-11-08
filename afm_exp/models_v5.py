"""Small, independently implemented matching experiments inspired by stereo/flow.

These are AFM adaptations, not reproductions of LightGlue, GMA, or IGEV.
The v4 implementation is kept unchanged for exact old checkpoint reconstruction.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .model import (DriftCorrector,RowHead,input_channels,fixed_descriptors,
                    cost_volume,overlap_cost_volume,warp_rows)


class EvidenceGate(nn.Module):
    """A per-sample, per-row, per-lag mixture; outputs are not calibrated confidence."""
    def __init__(self,lags,radius):
        super().__init__()
        self.lags,self.radius=lags,radius
        self.net=nn.Sequential(nn.Conv1d(5*lags,32,1),nn.GELU(),nn.Conv1d(32,lags,3,padding=1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,learned,physical,prior):
        b,_,r=learned.shape;s=2*self.radius+1
        left=learned.float().reshape(b,self.lags,s,r)
        right=physical.float().reshape(b,self.lags,s,r)
        # Fixed-temperature distributions summarize ambiguity, not displacement GT.
        lp=(left/.1).softmax(2);rp=(right/.1).softmax(2)
        entropy=lambda p:-(p*p.clamp_min(1e-8).log()).sum(2)/math.log(s)
        shift=torch.linspace(-1,1,s,device=learned.device)[None,None,:,None]
        difference=(lp*shift).sum(2)-(rp*shift).sum(2)
        evidence=torch.cat((left.amax(2),entropy(lp),right.amax(2),entropy(rp),difference),1)
        gate=(prior[None,:,None]+self.net(evidence).float()).sigmoid()
        return gate.repeat_interleave(s,dim=1)


class AttentionRowHead(nn.Module):
    """Local motion features plus one global row-attention block (180 tokens)."""
    def __init__(self,inputs,channels):
        super().__init__()
        self.local=RowHead(inputs,channels,dilations=(1,2,4,8))
        self.position=nn.Conv1d(1,channels,1)
        self.attention=nn.TransformerEncoderLayer(channels,4,dim_feedforward=2*channels,
                                                 dropout=0.,batch_first=True,norm_first=True)

    def forward(self,x):
        local=self.local.body(x)
        t=torch.linspace(-1,1,x.shape[-1],device=x.device)[None,None].expand(len(x),1,-1)
        context=local+self.position(t)
        global_features=self.attention(context.transpose(1,2)).transpose(1,2)
        return self.local.out(local+global_features).squeeze(1)


class GatedV5(DriftCorrector):
    def __init__(self,gate_mode='static',row_context=False,cost_scales=(1,),attention_head=False,**kwargs):
        if gate_mode not in ('static','fixed','dynamic'):raise ValueError('Unknown gate mode')
        if tuple(cost_scales) not in ((1,),(1,2)):raise ValueError('Use fine or simultaneous fine+coarse matching')
        if kwargs.get('matching','gated')!='gated':raise ValueError('V5 variants require gated matching')
        kwargs.setdefault('matching','gated');kwargs.setdefault('correlation_normalization','row')
        super().__init__(**kwargs)
        if self.feature_scales!=(1,1,1):raise ValueError('Do not mix stage pyramid with simultaneous scale experiments')
        if self.correlation_normalization not in ('row','overlap'):raise ValueError('V5 requires NCC')
        self.gate_mode,self.row_context=gate_mode,row_context
        self.cost_scales=tuple(cost_scales)
        self.config.update(architecture='gated_v5',gate_mode=gate_mode,row_context=row_context,
                           cost_scales=list(cost_scales),attention_head=attention_head)
        if gate_mode=='fixed':
            for p in self.fixed_gates:p.requires_grad_(False)
        if gate_mode=='dynamic':
            self.evidence_gates=nn.ModuleList([EvidenceGate(len(lags),self.radius) for lags in self.lags])
        channels=kwargs.get('channels',24);head_channels=kwargs.get('head_channels',64)
        if row_context:self.context=nn.Sequential(nn.Conv1d(2*channels,8,1),nn.GELU())
        if row_context or len(cost_scales)>1 or attention_head:
            head_type=AttentionRowHead if attention_head else RowHead
            self.heads=nn.ModuleList([head_type(len(lags)*(2*self.radius+1)*len(cost_scales)+(10 if row_context else 0),head_channels)
                                      for lags in self.lags])

    def match(self,features,lags):
        if self.correlation_normalization=='overlap':return overlap_cost_volume(features,lags,self.radius)
        return cost_volume(features,lags,self.radius,'row')

    def forward(self,raw):
        feat=input_channels(raw)
        for i,layer in enumerate(self.encoder):
            feat=layer(feat)
            if i==2:feat=self.style_mix(feat)
        fixed=fixed_descriptors(raw)
        dx=torch.zeros(raw.shape[0],raw.shape[2],device=raw.device)
        outputs=[]
        if self.row_context:
            row_features=torch.cat((feat.float().mean(3),feat.float().std(3,unbiased=False)),1)
            context=self.context(row_features)
            coordinate=torch.linspace(-.5,.5,raw.shape[2],device=raw.device)[None,None].expand(len(raw),1,-1)
        for stage,(head,lags) in enumerate(zip(self.heads,self.lags)):
            volumes=[]
            for scale in self.cost_scales:
                learned_features=feat if scale==1 else F.avg_pool2d(feat,(1,scale),stride=(1,scale))
                physical_features=fixed if scale==1 else F.avg_pool2d(fixed,(1,scale),stride=(1,scale))
                learned=self.match(warp_rows(learned_features,dx/scale),lags)
                physical=self.match(warp_rows(physical_features,dx/scale),lags)
                if self.gate_mode=='dynamic':
                    gate=self.evidence_gates[stage](learned,physical,self.fixed_gates[stage])
                else:
                    gate=self.fixed_gates[stage].sigmoid().repeat_interleave(2*self.radius+1)[None,:,None]
                volumes.append((1-gate)*learned+gate*physical)
            if self.row_context:volumes.extend((context.float(),coordinate,dx[:,None]/24.))
            # Every head emits an update in original pixels. Scales only index matching.
            dx=dx+head(torch.cat(volumes,1)).float()
            dx=dx-dx.mean(1,keepdim=True)
            outputs.append(dx)
        return outputs
