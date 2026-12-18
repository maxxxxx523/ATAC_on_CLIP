import torch
from func import clip_img_preprocessing
import torch.nn.functional as F

lower_limit, upper_limit = 0, 1
def clamp(X, lower_limit, upper_limit):
    return torch.max(torch.min(X, upper_limit), lower_limit)


def unsup_attack_linf(
    model, images, alpha=1/255, steps=10, epsilon=4/255
):
    """
    Label-free adversarial probe: maximize embedding distance
    """
    device = images.device
    delta = torch.zeros_like(images).to(device)

    #print(f"image: {images.shape}")

    if epsilon > 0:
        delta.uniform_(-epsilon, epsilon)
    delta = clamp(delta, lower_limit - images, upper_limit - images)
    delta.requires_grad = True

    with torch.no_grad():
        feat_ori = model.module.encode_image(clip_img_preprocessing(images),None)
        feat_ori_norm = F.normalize(feat_ori, dim=-1)

    #print(f"Embedding: {feat_ori_norm.shape}")

    for _ in range(steps):
        feat_att = model.module.encode_image(clip_img_preprocessing(images + delta),None)
        feat_att_norm = F.normalize(feat_att, dim=-1)
        feature_diff = feat_att_norm - feat_ori_norm

        # maximize L2 distance
        l2_loss = ((feature_diff**2).sum(1)).sum()
        grad = torch.autograd.grad(l2_loss, delta)[0]

        d = delta + alpha * torch.sign(grad)
        d = torch.clamp(d, min=-epsilon, max=epsilon)
        d = clamp(d, lower_limit - images, upper_limit - images)
        delta.data = d

    return delta.detach()