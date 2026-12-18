import torch
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from func import clip_img_preprocessing


class FixedRotation:
    def __init__(self, degrees: float):
        self.degrees = degrees

    def __call__(self, img):
        return TF.rotate(img, angle=self.degrees)


FIXED_AUGS = [
    T.Compose([T.RandomHorizontalFlip(p=1.0), T.ToTensor()]),
    T.Compose([FixedRotation(15),  T.ToTensor()]),
    T.Compose([FixedRotation(-15), T.ToTensor()]),
    T.Compose([FixedRotation(30),  T.ToTensor()]),
    T.Compose([FixedRotation(-30), T.ToTensor()]),
]

def _apply_aug(img_tensor: torch.Tensor, aug_id: int) -> torch.Tensor:
    """ 0-1 tensor → PIL → augmentations → tensor"""
    pil = TF.to_pil_image(img_tensor.cpu())
    return FIXED_AUGS[aug_id % len(FIXED_AUGS)](pil)



@torch.no_grad()
def corrected_prediction_batch(
    images,model, prompter, prompt_token,                              # [B,3,H,W]
    text_features,                        # [C, d]
    #use_proj: bool=True,
    tau_dir=0.85,
    alpha=7,
    num_aug=5,
    adaptive_weight: bool = False,
    return_tau=False,
    return_embeddings=False,
):

    device = images.device
    B      = images.size(0)
    prompt_token = None if prompt_token is None else prompt_token.to(device)

    f_adv = model.module.encode_image(
        prompter(clip_img_preprocessing(images)), prompt_token
    )
    f_adv = F.normalize(f_adv, dim=-1)                 # [B, d]

    drifts = []
    sims_to_adv = []  

    for aug_id in range(num_aug):
        aug_imgs = torch.stack([_apply_aug(x, aug_id) for x in images]).to(device)
        f_aug = model.module.encode_image(
            prompter(clip_img_preprocessing(aug_imgs)), prompt_token
        )
        f_aug = F.normalize(f_aug, dim=-1)             # [B, d]

        d = f_adv - f_aug                               # [B, d]
        drifts.append(d)                                # [B, d]

        # for adaptive_weights
        sims_to_adv.append(F.cosine_similarity(f_aug, f_adv, dim=-1))  # [B]

    drifts = torch.stack(drifts, dim=0)                 # [n, B, d]

    # We don't actually use this
    if adaptive_weight:
        raise TypeError("Adaptive weight is not supported!")
    else:
        delta_bar = drifts.mean(0)                      # [B, d]

    # directional consistency
    tau = (F.normalize(drifts, dim=-1) *
             F.normalize(delta_bar, dim=-1).unsqueeze(0)).sum(-1).mean(0)  # [B]

    if return_tau:
        return tau

    gate = (tau > tau_dir).float().unsqueeze(1)            # [B,1]

    f_corr = f_adv - alpha * delta_bar

    f_corr = F.normalize(torch.where(gate.bool(), f_corr, f_adv), dim=-1)   # [B,d]

    logits = f_corr @ text_features.T * model.module.logit_scale.exp()

    if return_embeddings:
        return f_adv,f_corr

    return logits


@torch.no_grad()
def get_text_emb(model, text_tokens):
    e_txt = model.module.encode_text(text_tokens)      # [C, D]
    e_txt = F.normalize(e_txt.float(), dim=-1)         # L2-norm
    return e_txt




