from __future__ import print_function

import argparse
import os
import time
import random
import logging
from tqdm import tqdm
from copy import deepcopy as dcopy
from itertools import islice
import time

import torch
from torch.cuda.amp import GradScaler, autocast

from replace import clip
from models.prompters import TokenPrompter, NullPrompter
from utils import *


from attacks.pgd import attack_pgd
from attacks.CW import attack_CW
from attacks.unsupervised import unsup_attack_linf


from func import clip_img_preprocessing, multiGPU_CLIP
from atac_utils import  corrected_prediction_batch


def parse_options():
    parser = argparse.ArgumentParser()

    parser.add_argument('--evaluate', type=bool, default=True) # eval mode
    parser.add_argument('--batch_size', type=int, default=16, help='batch_size')
    parser.add_argument('--max_batches', type=int, default=10000, help='max_batches')
    parser.add_argument('--num_workers', type=int, default=8, help='num of workers to use')
    parser.add_argument('--cache', type=str, default='./cache')    

    # ATAC (Augmentation-based Test time Adversarial Correction) setting
    parser.add_argument('--no_eval_atac',action='store_true', help='whether evaluate atac in this run')
    parser.add_argument('--victim_resume', type=str, default=None, help='model weights of victim to attack.')
    parser.add_argument('--seed', type=int, default=0, help='seed for initializing training')
    parser.add_argument('--outdir', type=str, default='./ATAC_results', help='log path')
    parser.add_argument('--tau', type=float, default=0.85, help='Only cosine similarities between augmented views embedding bigger than this will be counter attacked')
    parser.add_argument('--alpha',type=float, default=7, help='The counter attack strength')


    # test setting
    parser.add_argument('--test_set', default=['cifar10'], type=str, nargs='*') 
    


    # adversarial attack config
    parser.add_argument('--test_attack_type', type=str, default="pgd", choices=['pgd','CW','unsup'])
    parser.add_argument('--test_eps', type=float, default=1,help='test attack budget')
    parser.add_argument('--test_numsteps', type=int, default=10)
    parser.add_argument('--test_stepsize', type=float, default=1)



    # model
    parser.add_argument('--model', type=str, default='clip')
    parser.add_argument('--arch', type=str, default='vit_b32')
    parser.add_argument('--method', type=str, default='null_patch',
                        choices=['null_patch'], help='choose visual prompting method')
    parser.add_argument('--name', type=str, default='')
    parser.add_argument('--prompt_size', type=int, default=30, help='size for visual prompts')
    parser.add_argument('--add_prompt_size', type=int, default=0, help='size for additional visual prompts')

    # data
    parser.add_argument('--root', type=str, default='./data', help='dataset path')
    parser.add_argument('--dataset', type=str, default='tinyImageNet', help='dataset used for AFT methods')
    parser.add_argument('--image_size', type=int, default=224, help='image size')
    


    args = parser.parse_args()
    return args



def validate(args, val_dataset_name, model, model_text, model_image,
             prompter, add_prompter, criterion, visual_model_orig=None,
             clip_visual=None
    ):
    
    logging.info(f"Evaluate with Attack method: {args.test_attack_type}")

    dataset_num = len(val_dataset_name)
    all_clean_org, all_clean_atac, all_adv_org, all_adv_atac = {},{},{},{}
    test_stepsize = args.test_stepsize



    for cnt in range(dataset_num):
        val_dataset, val_loader = load_val_dataset(args, val_dataset_name[cnt])
        dataset_name = val_dataset_name[cnt]
        texts = get_text_prompts_val([val_dataset], [dataset_name])[0]


        batch_time = AverageMeter('Time', ':6.3f')
        top1_org = AverageMeter('Original Acc@1', ':6.2f')
        top1_org_atac = AverageMeter('ATAC Acc@1', ':6.2f')
        top1_adv = AverageMeter('Adv Original Acc@1', ':6.2f')
        top1_adv_atac = AverageMeter('Adv ATAC Acc@1', ':6.2f')

        # switch to evaluation mode
        prompter.eval()
        add_prompter.eval()
        model.eval()

        text_tokens = clip.tokenize(texts).to(device)
        with torch.no_grad():                              
            text_features = model.module.encode_text(text_tokens) 
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        end = time.time()
        
        total_batches = min(len(val_loader), args.max_batches)

        for images, target in tqdm(islice(val_loader, total_batches),total=total_batches):

            images = images.to(device)
            target = target.to(device)

            with autocast():

                # original acc of clean images
                with torch.no_grad():
                    clean_output,_,_,_ = multiGPU_CLIP(
                        None, None, None, model, prompter(clip_img_preprocessing(images)),
                        text_tokens = text_tokens,
                        prompt_token = None, dataset_name = dataset_name
                    )
                    clean_acc = accuracy(clean_output, target, topk=(1,))
                    top1_org.update(clean_acc[0].item(), images.size(0))

                    
                # augmentation counter attack on clean images
                #Notice that clip preprocessing is done within the method
                if not args.no_eval_atac:
                    logits_corr=corrected_prediction_batch(model=model,
                                                        prompter=prompter,
                                                        prompt_token=None,
                                                        images=images,
                                                        text_features=text_features,
                                                        tau_dir=args.tau,
                                                        alpha=args.alpha,
                                                        )  
                    
                    acc1 = accuracy(logits_corr, target, topk=(1,))[0]   
                    top1_org_atac.update(acc1.item(), images.size(0))


                # generate adv samples for this batch
                torch.cuda.empty_cache()
                if args.test_attack_type == "pgd":
                    delta_prompt = attack_pgd(args, prompter, model, model_text, model_image, add_prompter, criterion,
                                              images, target, test_stepsize, args.test_numsteps, 'l_inf',
                                              text_tokens=text_tokens, epsilon=args.test_eps, dataset_name=dataset_name)
                    attacked_images = images + delta_prompt
                elif args.test_attack_type == "CW":
                    delta_prompt = attack_CW(args, prompter, model, model_text, model_image, add_prompter, criterion,
                                             images, target, text_tokens,
                                             test_stepsize, args.test_numsteps, 'l_inf', epsilon=args.test_eps)
                    attacked_images = images + delta_prompt
                    
                elif args.test_attack_type == 'unsup':
                    delta = unsup_attack_linf(model, images, alpha=test_stepsize, steps=args.test_numsteps, epsilon=args.test_eps)
                    attacked_images = images + delta


                # acc of adv images without defense
                with torch.no_grad():
                    adv_output,_,_,_ = multiGPU_CLIP(
                        None,None,None, model, prompter(clip_img_preprocessing(attacked_images)),
                        text_tokens, prompt_token=None, dataset_name=dataset_name 
                    )
                    adv_acc = accuracy(adv_output, target, topk=(1,))
                    top1_adv.update(adv_acc[0].item(), images.size(0))
                

                # acc of adv images under atac
                if not args.no_eval_atac:
                    logits_corr=corrected_prediction_batch(model=model,
                                                        prompter=prompter,
                                                        prompt_token=None,
                                                        images=attacked_images,
                                                        text_features=text_features,
                                                        tau_dir=args.tau,
                                                        alpha=args.alpha,
                                                        )  
                    
                    adv_acc1 = accuracy(logits_corr, target, topk=(1,))[0]   
                    top1_adv_atac.update(adv_acc1.item(), images.size(0))



            batch_time.update(time.time() - end)
            end = time.time()


        torch.cuda.empty_cache()
        clean_acc = top1_org.avg
        clean_atac_acc = top1_org_atac.avg
        adv_acc = top1_adv.avg
        adv_atac_acc = top1_adv_atac.avg

        all_clean_org[dataset_name] = clean_acc
        all_clean_atac[dataset_name] = clean_atac_acc
        all_adv_org[dataset_name] = adv_acc
        all_adv_atac[dataset_name] = adv_atac_acc

        show_text = f"{dataset_name}:\n\t"
        show_text += f"- clean acc.  {clean_acc:6.2f} | atac: {clean_atac_acc:6.2f} ({clean_atac_acc-clean_acc:+6.2f})\n\t"
        show_text += f"- robust acc. {adv_acc:6.2f} | atac: {adv_atac_acc:6.2f} ({adv_atac_acc-adv_acc:+6.2f})"


        
        logging.info(show_text)

    all_clean_org_avg = np.mean([all_clean_org[name] for name in all_clean_org]).item()
    all_clean_atac_avg = np.mean([all_clean_atac[name] for name in all_clean_atac]).item()
    all_adv_org_avg = np.mean([all_adv_org[name] for name in all_adv_org]).item()
    all_adv_atac_avg = np.mean([all_adv_atac[name] for name in all_adv_atac]).item()


    show_text = f"===== SUMMARY ACROSS {dataset_num} DATASETS =====\n\t"
    show_text += f"AVG acc. {all_clean_org_avg:.2f} (atac: {all_clean_atac_avg:.2f})\n\t"
    show_text += f"AVG acc. {all_adv_org_avg:.2f} (atac: {all_adv_atac_avg:.2f})"
    logging.info(show_text)



    return all_clean_org_avg, all_adv_org_avg

device = "cuda" if torch.cuda.is_available() else "cpu"

def main():

    args = parse_options()

    outdir = args.outdir if args.outdir is not None else "ATAC_results"
    outdir = os.path.join(outdir, f"{args.test_attack_type}_eps_{args.test_eps}_numsteps_{args.test_numsteps}")
    os.makedirs(outdir, exist_ok=True)

    args.test_eps = args.test_eps / 255.
    args.test_stepsize = args.test_stepsize / 255.

    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    log_filename = ""
    log_filename += f"atac_tau_{args.tau}_alpha_{args.alpha}_seed_{seed}.log".replace(" ", "")
    log_filename = os.path.join(outdir, log_filename)
    logging.basicConfig(
        filename = log_filename,
        level = logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    logging.info(args)

    imagenet_root = './data/ImageNet'
    tinyimagenet_root = "./data/tiny-imagenet-200"
    args.imagenet_root = imagenet_root
    args.tinyimagenet_root = tinyimagenet_root

    # load model
    model, _ = clip.load('ViT-B/32', device, jit=False, prompt_len=0)
    for p in model.parameters():
        p.requires_grad = False
    convert_models_to_fp32(model)

    if args.victim_resume: # employ ATAC on AFT checkpoints
        clip_visual = dcopy(model.visual)
        model = load_checkpoints2(args, args.victim_resume, model, None)
    else:                  # employ ATAC on the original CLIP
        clip_visual = None

    model = torch.nn.DataParallel(model)
    model.eval()

    prompter = NullPrompter()
    add_prompter = TokenPrompter(0)
    #Equivalent to doing nothing

    prompter = torch.nn.DataParallel(prompter).cuda()
    add_prompter = torch.nn.DataParallel(add_prompter).cuda()
    logging.info("done loading model.")

    if len(args.test_set) == 0:
        test_set = DATASETS
    else:
        test_set = args.test_set

    # criterion to compute attack loss, the reduction of 'sum' is important for effective attacks
    criterion_attack = torch.nn.CrossEntropyLoss(reduction='sum').to(device)


    validate(
        args, test_set, model, None, None, prompter,
        add_prompter, criterion_attack, None, clip_visual
    )

if __name__ == "__main__":
    main()
