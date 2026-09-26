"""Proper, bounded camera-frame corrections with an exact first-camera anchor."""
import math

def bounded_camera_views(raw, base_views, rotation_degrees=3., translation_bound=.05):
    import torch
    if raw.ndim != 2 or raw.shape[1] != 6 or len(raw) < 2 or base_views.shape != (len(raw),4,4):
        raise ValueError('Camera correction shapes differ')
    if not (math.isfinite(rotation_degrees) and 0 < rotation_degrees < 180 and math.isfinite(translation_bound) and translation_bound > 0):
        raise ValueError('Invalid camera correction bounds')
    active = torch.cat((torch.zeros_like(raw[:1]), torch.ones_like(raw[1:])),dim=0)
    bounded = raw.tanh() * active
    rotation = bounded[:,:3] * (math.radians(rotation_degrees)/math.sqrt(3))
    translation = bounded[:,3:] * translation_bound
    x,y,z = rotation.unbind(-1); zero = torch.zeros_like(x)
    skew = torch.stack((zero,-z,y,z,zero,-x,-y,x,zero),dim=-1).reshape(-1,3,3)
    proper = torch.matrix_exp(skew)
    top = torch.cat((proper, translation.unsqueeze(-1)),dim=-1)
    bottom = torch.zeros_like(base_views[:,:1]); bottom[:,:,3] = 1
    delta = torch.cat((top,bottom),dim=1)
    return delta @ base_views
