  2) Calibrates a verification threshold at target FAR on dev (cosine similarity)
  4) Reports ASR @ target FAR (success if cos(phi(x_adv), phi(x_ref)) < tau)
via torchvision Normalize(mean=[0.5]*3, std=[0.5]*3), matching FaceNet usage
Usage example (LFW):
python fgsm_obfuscation_eval.py \
  --dataset-dir \
  	"/Users/omartahir/Desktop/Final Year Project V4/Final Year Project V2/Final Year Project V2/AdvBiom_Replication_Project/data/face/LFW-AdvBiom" \
  --model-path \
  	"/Users/omartahir/Desktop/Final Year Project V4/Final Year Project V2/Final Year Project V2/AdvBiom_Replication_Project/models/face/facenet/facenet_best.pt" \
  --epsilon 0.15 --far 0.001 --dev-ratio 0.7 --seed 42
import argparse
import json
import os
from pathlib import Path
import random
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from facenet_pytorch import InceptionResnetV1
import torch.nn.functional as F
def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
def list_identities(root: Path) -> Dict[str, List[Path]]:
    id_to_images: Dict[str, List[Path]] = {}
    for pid_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        images = [q for q in pid_dir.iterdir() if q.suffix.lower() in {'.jpg', '.jpeg', '.png'}]
        if images:
            id_to_images[pid_dir.name] = sorted(images)
    return id_to_images
def split_identities(id_to_images: Dict[str, List[Path]], dev_ratio: float, seed: int) -> Tuple[List[str], List[str]]:
    ids = sorted(id_to_images.keys())
    rng = random.Random(seed)
    rng.shuffle(ids)
    k = max(1, int(len(ids) * dev_ratio))
    dev_ids = ids[:k]
    eval_ids = ids[k:]
    dev_ids = [i for i in dev_ids if len(id_to_images[i]) >= 2]
    eval_ids = [i for i in eval_ids if len(id_to_images[i]) >= 2]
    return dev_ids, eval_ids
def load_image(path: Path, device: torch.device) -> torch.Tensor:
    img = Image.open(str(path)).convert('RGB')
    tfm = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    return tfm(img).unsqueeze(0).to(device)
def calibrate_threshold_far(dev_ids: List[str], id_to_images: Dict[str, List[Path]], model: InceptionResnetV1, far: float, device: torch.device) -> float:
    gallery_paths = {pid: id_to_images[pid][0] for pid in dev_ids}
    with torch.no_grad():
        pid_to_emb = {}
        for pid, p in gallery_paths.items():
            img_t = load_image(p, device)
            emb = model(img_t)
            pid_to_emb[pid] = F.normalize(emb, p=2, dim=1)
    impostor_scores: List[float] = []
    pids = list(pid_to_emb.keys())
    for i in range(len(pids)):
        for j in range(i + 1, len(pids)):
            a = pid_to_emb[pids[i]]
            b = pid_to_emb[pids[j]]
            s = F.cosine_similarity(a, b).item()
            impostor_scores.append(s)
    if len(impostor_scores) == 0:
        raise RuntimeError('Not enough dev identities to compute impostor scores')
    impostor_scores = np.array(impostor_scores, dtype=np.float32)
    q = 1.0 - far
    tau = float(np.quantile(impostor_scores, q))
    return tau
def fgsm_obfuscate_probe(probe_img: torch.Tensor, ref_emb: torch.Tensor, model: InceptionResnetV1, epsilon: float) -> torch.Tensor:
    x_adv = probe_img.clone().detach().requires_grad_(True)
    emb_raw = model(x_adv)
    emb = F.normalize(emb_raw, p=2, dim=1)
    loss = F.cosine_similarity(emb, ref_emb.detach()).mean()
    loss.backward()
    with torch.no_grad():
        grad_sign = x_adv.grad.sign()
        x_adv = x_adv - epsilon * grad_sign
        x_adv = x_adv.clamp(-1.0, 1.0)
    return x_adv.detach()
def evaluate_obfuscation(eval_ids: List[str], id_to_images: Dict[str, List[Path]], model: InceptionResnetV1, tau: float, epsilon: float, device: torch.device, max_pairs: int = 0) -> Dict[str, float]:
    total_pairs = 0
    successes = 0
    for pid in eval_ids:
        images = id_to_images[pid]
        ref_path = images[0]
        ref_img = load_image(ref_path, device)
        with torch.no_grad():
            ref_emb = model(ref_img)
            ref_emb = F.normalize(ref_emb, p=2, dim=1)
        for probe_path in images[1:]:
            probe_img = load_image(probe_path, device)
            adv_img = fgsm_obfuscate_probe(probe_img, ref_emb, model, epsilon)
            with torch.no_grad():
                adv_emb = model(adv_img)
                adv_emb = F.normalize(adv_emb, p=2, dim=1)
                sim = F.cosine_similarity(adv_emb, ref_emb).item()
            success = sim < tau
            successes += int(success)
            total_pairs += 1
            if max_pairs > 0 and total_pairs >= max_pairs:
                asr = successes / total_pairs if total_pairs > 0 else 0.0
                return {
                    'num_pairs': total_pairs,
                    'num_success': successes,
                    'asr': asr,
                }
    asr = successes / total_pairs if total_pairs > 0 else 0.0
    return {
        'num_pairs': total_pairs,
        'num_success': successes,
        'asr': asr,
    }
def main():
    parser = argparse.ArgumentParser(description='FGSM obfuscation evaluation @ target FAR (FaceNet baseline)')
    parser.add_argument('--dataset-dir', type=Path, required=True, help='Aligned benign dataset root (e.g., LFW-AdvBiom)')
    parser.add_argument('--model-path', type=Path, required=True, help='Path to FaceNet checkpoint (facenet_best.pt/final.pt)')
    parser.add_argument('--epsilon', type=float, default=0.15, help='FGSM epsilon in normalized [-1,1] space')
    parser.add_argument('--far', type=float, default=0.001, help='Target FAR for threshold calibration (e.g., 0.001 for 0.1%)')
    parser.add_argument('--dev-ratio', type=float, default=0.7, help='Fraction of identities for dev calibration; rest for eval')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-dev-identities', type=int, default=0, help='Limit number of dev identities for tau calibration (0 = all)')
    parser.add_argument('--output', type=Path, default=Path('./fgsm_obfuscation_eval_summary.json'))
    parser.add_argument('--max-eval-pairs', type=int, default=0, help='Limit number of eval genuine pairs (0 = all)')
    args = parser.parse_args()
    set_seed(args.seed)
    device = select_device()
    print(f'Using device: {device}')
    if not args.dataset_dir.exists():
        raise FileNotFoundError(f'Dataset dir not found: {args.dataset_dir}')
    id_to_images = list_identities(args.dataset_dir)
    if len(id_to_images) == 0:
        raise RuntimeError('No identities with images found in dataset dir')
    dev_ids, eval_ids = split_identities(id_to_images, args.dev_ratio, args.seed)
    if len(dev_ids) < 2 or len(eval_ids) < 1:
        raise RuntimeError(f'Insufficient identities after split (dev={len(dev_ids)}, eval={len(eval_ids)})')
    if args.max_dev_identities and len(dev_ids) > args.max_dev_identities:
        rng = random.Random(args.seed)
        dev_ids = rng.sample(dev_ids, args.max_dev_identities)
    print(f'Dev identities: {len(dev_ids)} | Eval identities: {len(eval_ids)}', flush=True)
    model = InceptionResnetV1(pretrained=None).to(device)
    model.eval()
    if args.model_path and args.model_path.exists():
        print(f'Loading FaceNet weights: {args.model_path}')
        checkpoint = torch.load(str(args.model_path), map_location=device)
        state_dict = checkpoint['model_state_dict']
        filtered_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('logits.')}
        model.load_state_dict(filtered_state_dict, strict=False)
    else:
        print('WARNING: model_path not found; using default weights')
    tau = calibrate_threshold_far(dev_ids, id_to_images, model, args.far, device)
    print(f'Calibrated tau @ FAR={args.far:.4f}: {tau:.6f}', flush=True)
    results = evaluate_obfuscation(eval_ids, id_to_images, model, tau, args.epsilon, device, max_pairs=args.max_eval_pairs)
    print(f"ASR @ FAR={args.far:.4f}, epsilon={args.epsilon}: {results['asr']*100:.2f}%  "
          f"({results['num_success']}/{results['num_pairs']})", flush=True)
    summary = {
        'dataset_dir': str(args.dataset_dir),
        'model_path': str(args.model_path),
        'device': str(device),
        'epsilon': args.epsilon,
        'far': args.far,
        'dev_identities': len(dev_ids),
        'eval_identities': len(eval_ids),
        'tau': tau,
        'max_eval_pairs': args.max_eval_pairs,
        'max_dev_identities': args.max_dev_identities,
        **results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'Summary written to: {args.output}')
if __name__ == '__main__':
    main()
