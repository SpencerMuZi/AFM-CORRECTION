"""Source-family development holdouts; never read any test split."""
import math


def configure_holdout(generation,selection):
    families=list(generation["train_families"])
    held=list(selection.get("holdout_families",[]))
    if held and selection.get("drift_probe"):
        raise ValueError("Do not combine morphology holdouts with the drift-only protocol")
    weight=selection.get("holdout_weight",.5)
    if len(set(held))!=len(held) or not set(held)<=set(families):
        raise ValueError("Development holdouts must be unique source training families")
    if held and (len(held)==len(families) or not 0<weight<1):
        raise ValueError("Holdouts require remaining training families and 0 < holdout_weight < 1")
    return {**generation,"train_families":[f for f in families if f not in held]}


def validation_score(report,selection):
    held=selection.get("holdout_families",[])
    identity_weight=selection.get("identity_weight",0.)
    if not math.isfinite(identity_weight) or identity_weight<0:
        raise ValueError("identity_weight must be finite and nonnegative")
    metric=report["macro_dx_mae_px"]
    if selection.get("drift_probe"):
        weight=selection["drift_probe"].get("weight",.5)
        if not 0<weight<1:raise ValueError("drift_probe.weight must be in (0,1)")
        probe=report["drift_probe"]["macro_dx_mae_px"]
        metric=(1-weight)*metric+weight*probe
        report.update(drift_probe_macro_dx_mae_px=probe,drift_probe_weight=weight)
    if held:
        groups=report["by_family"]
        if not set(held)<set(groups):
            raise ValueError("Validation must contain held-out and training families")
        train=[v["dx_mae_px"] for f,v in groups.items() if f not in held]
        unseen=[groups[f]["dx_mae_px"] for f in held]
        train_macro=sum(train)/len(train)
        holdout_macro=sum(unseen)/len(unseen)
        weight=selection.get("holdout_weight",.5)
        metric=(1-weight)*train_macro+weight*holdout_macro
        report.update(development_train_macro_dx_mae_px=train_macro,
                      development_holdout_macro_dx_mae_px=holdout_macro,
                      development_holdout_families=held,development_holdout_weight=weight)
    if identity_weight:
        metric+=identity_weight*report["identity_macro_dx_mae_px"]
    if not math.isfinite(metric):
        raise FloatingPointError("Nonfinite validation selection score")
    if selection.get('guards'):
        measured={
            'id_mae_max':report['macro_dx_mae_px'],
            'id_rmse_max':sum(r['image_rmse_nm'] for r in report['samples'])/len(report['samples']),
            'probe_mae_max':report['drift_probe']['macro_dx_mae_px'],
            'probe_rmse_max':sum(r['image_rmse_nm'] for r in report['drift_probe']['samples'])/len(report['drift_probe']['samples']),
            'identity_mae_max':report['identity_macro_dx_mae_px'],
        }
        violations={}
        for key,limit in selection['guards'].items():
            if key not in measured or not math.isfinite(limit) or limit<=0:
                raise ValueError(f'Unknown or invalid validation guard: {key}')
            if not math.isfinite(measured[key]):raise FloatingPointError('Nonfinite guarded metric')
            violations[key]=max(0.,measured[key]/limit-1.)
        feasible=all(v==0. for v in violations.values())
        # Feasible scores are <1, infeasible scores >=1. An arbitrarily good
        # probe mean can never compensate for violating an ID/identity guard.
        raw_metric=metric
        if raw_metric<0:raise ValueError('Selection errors must be nonnegative')
        bounded=raw_metric/(1+raw_metric)
        metric=bounded if feasible else 1.+sum(violations.values())+.001*bounded
        report.update(unconstrained_selection_score=raw_metric,guard_feasible=feasible,
                      guard_metrics=measured,guard_relative_violations=violations)
    report.update(selection_score=metric,selection_identity_weight=identity_weight)
    return metric
