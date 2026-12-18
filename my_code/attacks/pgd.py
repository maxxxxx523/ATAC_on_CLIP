import torch
from func import clip_img_preprocessing, multiGPU_CLIP, multiGPU_CLIP_image_logits

lower_limit, upper_limit = 0, 1
def clamp(X, lower_limit, upper_limit):
    return torch.max(torch.min(X, upper_limit), lower_limit)

def attack_pgd(args, prompter, model, model_text, model_image, add_prompter, criterion, X, target, alpha,
               attack_iters, norm, text_tokens=None, restarts=1, early_stop=False, epsilon=0, dataset_name=None):
    delta = torch.zeros_like(X).cuda()
    if norm == "l_inf":
        delta.uniform_(-epsilon, epsilon)
    elif norm == "l_2":
        delta.normal_()
        d_flat = delta.view(delta.size(0), -1)
        n = d_flat.norm(p=2, dim=1).view(delta.size(0), 1, 1, 1)
        r = torch.zeros_like(n).uniform_(0, 1)
        delta *= r / n * epsilon
    else:
        raise ValueError
    delta = clamp(delta, lower_limit - X, upper_limit - X)
    delta.requires_grad = True

    # turn off model parameters temporarily
    tunable_param_names = []
    for n,p in model.module.named_parameters():
        if p.requires_grad: 
            tunable_param_names.append(n)
            p.requires_grad = False

    for iter in range(attack_iters):
        prompted_images = prompter(clip_img_preprocessing(X + delta))
        prompt_token = add_prompter()

        output, _, _, _ = multiGPU_CLIP(
            args, model_image, model_text, model, prompted_images,
            text_tokens=text_tokens, prompt_token=prompt_token, dataset_name=dataset_name
        )

        loss = criterion(output, target)
        grad = torch.autograd.grad(loss, delta)[0]

        d = delta[:, :, :, :]
        g = grad[:, :, :, :]
        x = X[:, :, :, :]

        if norm == "l_inf":
            d = torch.clamp(d + alpha * torch.sign(g), min=-epsilon, max=epsilon)
        elif norm == "l_2":
            g_norm = torch.norm(g.view(g.shape[0], -1), dim=1).view(-1, 1, 1, 1)
            scaled_g = g / (g_norm + 1e-10)
            d = (d + scaled_g * alpha).view(d.size(0), -1).renorm(p=2, dim=0, maxnorm=epsilon).view_as(d)

        d = clamp(d, lower_limit - x, upper_limit - x)
        delta.data[:, :, :, :] = d

        # ---------- ✅ Early stopping 逻辑 ----------
        if early_stop:
            # 找出当前 batch 中已经被成功攻击（即模型分类错误）的样本
            with torch.no_grad():
                pred = output.argmax(dim=1)
                correct_mask = (pred == target)  # True 表示未被成功攻击
            # 若所有样本均已被成功攻击（即没有正确分类的），则提前停止
            if not correct_mask.any():
                break
        # -------------------------------------------

    # turn on model parameters again
    for n,p in model.module.named_parameters():
        if n in tunable_param_names:
            p.requires_grad = True

    return delta
