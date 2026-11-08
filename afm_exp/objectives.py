import numpy as np
import torch
from torch.nn import functional as F
from .model import warp_rows


def masked_mean(values,mask):
    mask=mask.to(values.dtype)
    dims=tuple(range(1,values.ndim))
    return ((values*mask).sum(dims)/mask.sum(dims).clamp_min(1)).mean()


def training_loss(estimates,batch,weights):
    target=batch["dx"]
    curve=sum(w*F.smooth_l1_loss(pred,target,beta=.5) for w,pred in zip((.3,.6,1.),estimates))
    diff=F.smooth_l1_loss(estimates[-1].diff(dim=1),target.diff(dim=1),beta=.1)
    # Only the geometry image enters this term. Known noise is not something
    # a coordinate transformation can invert. The network input remains raw.
    corrected=warp_rows(batch["geometry_raw"],estimates[-1])
    scale=batch["clean"].flatten(1).std(1).clamp_min(1.)[:,None,None,None]
    residual=(corrected-batch["clean"])/scale
    mask=batch["valid_mask"]
    image=masked_mean(residual.abs(),mask)
    gx=masked_mean(residual.diff(dim=3).abs(),mask[:,:,:,1:]&mask[:,:,:,:-1])
    gy=masked_mean(residual.diff(dim=2).abs(),mask[:,:,1:,:]&mask[:,:,:-1,:])
    gradient=(gx+gy)/2
    total=curve+weights["difference"]*diff+weights["image"]*image+weights["gradient"]*gradient
    parts={"curve":float(curve.detach()),"difference":float(diff.detach()),
           "image":float(image.detach()),"gradient":float(gradient.detach())}
    if weights.get("shear",0)>0:
        coordinate=torch.linspace(-.5,.5,target.shape[1],device=target.device)[None,:]
        slope=lambda p:(p*coordinate).sum(1)/coordinate.square().sum()
        shear=F.smooth_l1_loss(slope(estimates[-1]),slope(target),beta=.5)
        total=total+weights["shear"]*shear
        parts["shear"]=float(shear.detach())
    return total,parts


def identity_input(batch):
    """Zero-drift view with the SAME additive noise; never flatten real heights."""
    return batch["clean"]+(batch["raw"]-batch["geometry_raw"])


def regularization_loss(model,estimates,batch,weights):
    total=estimates[-1].new_zeros(())
    parts={"identity":0.,"equivariance":0.}
    if weights.get("identity",0)>0:
        zero_predictions=model(identity_input(batch))
        identity=sum(w*F.smooth_l1_loss(p,torch.zeros_like(p),beta=.5)
                     for w,p in zip((.3,.6,1.),zero_predictions))
        total=total+weights["identity"]*identity
        parts["identity"]=float(identity.detach())
    if weights.get("equivariance",0)>0:
        # Reflect x and invert height: dx must change sign, rows stay in order.
        reflected=model(-batch["raw"].flip(-1))[-1]
        equivariance=F.smooth_l1_loss(reflected,-estimates[-1].detach(),beta=.5)
        total=total+weights["equivariance"]*equivariance
        parts["equivariance"]=float(equivariance.detach())
    return total,parts


@torch.no_grad()
def evaluate_loader(model,loader,device,include_identity=False):
    model.eval()
    rows=[]
    identity_groups={}
    for batch in loader:
        data={k:v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()}
        pred=model(data["raw"])[-1]
        if include_identity:
            identity_error=model(identity_input(data))[-1].abs().mean(1).cpu().tolist()
            for family,error in zip(batch["family"],identity_error):
                identity_groups.setdefault(family,[]).append(error)
        mask=data["valid_mask"]
        corrected=warp_rows(data["raw"],pred)
        geometry=warp_rows(data["geometry_raw"],pred)
        oracle=warp_rows(data["geometry_raw"],data["dx"])
        for j in range(len(pred)):
            m=mask[j]
            error=(pred[j]-data["dx"][j]).abs()
            signed_error=pred[j]-data["dx"][j]
            row_coordinate=torch.linspace(-.5,.5,len(signed_error),device=signed_error.device)
            shear=(signed_error*row_coordinate).sum()/row_coordinate.square().sum()
            nonaffine=signed_error-signed_error.mean()-shear*row_coordinate
            rmse=lambda a,b:float(torch.sqrt(torch.mean((a[m]-b[m])**2)).cpu())
            rq=lambda a:float(torch.sqrt(torch.mean((a[m]-a[m].mean())**2)).cpu())
            clean_rq=rq(data["clean"][j])
            corrected_rq=rq(corrected[j])
            rows.append({"id":batch["sample_id"][j],"family":batch["family"][j],
                         "dx_mae_px":float(error.mean().cpu()),"dx_max_error_px":float(error.max().cpu()),
                         "dx_nonaffine_mae_px":float(nonaffine.abs().mean().cpu()),
                         "dx_shear_error_across_scan_px":float(shear.abs().cpu()),
                         "no_correction_dx_mae_px":float(data["dx"][j].abs().mean().cpu()),
                         "image_rmse_nm":rmse(corrected[j],data["clean"][j]),
                         "geometry_rmse_nm":rmse(geometry[j],data["clean"][j]),
                         "clean_rq_nm":clean_rq,"corrected_rq_nm":corrected_rq,
                         "rq_absolute_error_nm":abs(corrected_rq-clean_rq),
                         "oracle_geometry_rmse_nm":rmse(oracle[j],data["clean"][j]),
                         "no_correction_image_rmse_nm":rmse(data["raw"][j],data["clean"][j])})
            if "drift_kind" in batch:
                rows[-1]["drift_kind"]=batch["drift_kind"][j]
    groups={}
    for family in sorted({r["family"] for r in rows}):
        group=[r for r in rows if r["family"]==family]
        errors=np.array([r["dx_mae_px"] for r in group])
        groups[family]={"n":len(group),"dx_mae_px":float(errors.mean()),"dx_median_px":float(np.median(errors)),
                        "dx_p90_px":float(np.percentile(errors,90)),"failure_rate_over_2px":float((errors>2).mean()),
                        **{key:float(np.mean([r[key] for r in group])) for key in (
                            "image_rmse_nm","geometry_rmse_nm","oracle_geometry_rmse_nm","rq_absolute_error_nm",
                            "dx_nonaffine_mae_px","dx_shear_error_across_scan_px",
                            "no_correction_dx_mae_px","no_correction_image_rmse_nm")}}
    report={"macro_dx_mae_px":float(np.mean([v["dx_mae_px"] for v in groups.values()])),
            "by_family":groups,"samples":rows}
    if rows and "drift_kind" in rows[0]:
        by_kind={}
        for kind in sorted({r["drift_kind"] for r in rows}):
            selected=[r for r in rows if r["drift_kind"]==kind]
            by_kind[kind]={"n":len(selected),"mean_dx_mae_px":float(np.mean([r["dx_mae_px"] for r in selected])),
                           "image_rmse_nm":float(np.mean([r["image_rmse_nm"] for r in selected]))}
        report["by_drift_kind"]=by_kind
    if include_identity:
        report["identity_by_family_dx_mae_px"]={k:float(np.mean(v)) for k,v in identity_groups.items()}
        report["identity_macro_dx_mae_px"]=float(np.mean(list(report["identity_by_family_dx_mae_px"].values())))
    return report
