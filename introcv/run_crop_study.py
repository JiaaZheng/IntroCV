"""Fixed-grid high-resolution crop study; all fitting/calibration uses normal images.

The global branch is the saved baseline. Four 60%-width/height crops are taken
from the original RGB image and independently encoded at 448 pixels. The crop
branch uses normal global and crop descriptors from the same reference images.
This is a crop-plus-expanded-view-bank intervention, not resolution alone.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .common import (ROOT, SSD, CATEGORIES, manifest, storage_path, dump,
                     normal_threshold, tail_score, to_map, evaluate)
from .extract_features import OfflineDINO
from .run_dino import Memory, foreground
from src.utils import rotate_image, limit_cpu_threads

BASE = SSD / 'final_studies' / 'crops_v1'
BOXES = [(0., 0., .6, .6), (.4, 0., 1., .6),
         (0., .4, .6, 1.), (.4, .4, 1., 1.)]


def crop_boxes(width, height):
    return [(round(x0*width), round(y0*height), round(x1*width), round(y1*height))
            for x0, y0, x1, y1 in BOXES]


def extract(model, records, output, rotation=False, batch_size=24):
    marker = output.with_suffix('.json')
    expected = [r['id'] for r in records]
    if marker.exists():
        meta = json.loads(marker.read_text())
        assert meta['ids'] == expected and meta['rotation'] == rotation
        return np.load(output, mmap_mode='r'), meta
    count = len(records) * (8 if rotation else 1) * 4
    output.parent.mkdir(parents=True, exist_ok=True)
    array = np.lib.format.open_memmap(output, mode='w+', dtype=np.float32,
                                    shape=(count, 1024, 384))
    mean = torch.tensor([.485, .456, .406], device='cuda')[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device='cuda')[None, :, None, None]
    pending, pos = [], 0
    start = time.perf_counter()

    def flush():
        nonlocal pos
        x = torch.from_numpy(np.stack(pending)).to('cuda').permute(0, 3, 1, 2).float()/255
        with torch.inference_mode():
            y = model.get_intermediate_layers((x-mean)/std, n=[11])[0]
        array[pos:pos+len(x)] = y.cpu().numpy()
        pos += len(x)
        pending.clear()

    for record in records:
        image = cv2.cvtColor(cv2.imread(str(storage_path(record['path']))), cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        for angle in (range(8) if rotation else [0]):
            for x0, y0, x1, y1 in crop_boxes(w, h):
                tile = cv2.resize(image[y0:y1, x0:x1], (448, 448), interpolation=cv2.INTER_AREA)
                if rotation:
                    tile = rotate_image(tile, angle*45)
                pending.append(tile)
                if len(pending) == batch_size:
                    flush()
    if pending:
        flush()
    array.flush()
    torch.cuda.synchronize()
    meta = dict(ids=expected, rotation=rotation, shape=list(array.shape),
                elapsed_s=time.perf_counter()-start,
                crop_boxes_normalized=BOXES, batch_size=batch_size,
                view_order='record, rotation, tile', input_size=448,
                original_pixels=True, precision='FP32')
    dump(marker, meta)
    return np.load(output, mmap_mode='r'), meta


def foreground_cache(cat, split, features):
    path = BASE/'cache'/cat/f'{split}_foreground.npy'
    if path.exists():
        result = np.load(path)
        assert result.shape == (len(features), 32, 32)
        return result
    result = np.stack([foreground(f).reshape(32, 32) for f in features])
    np.save(path, result)
    return result


def score_crops(features, keep, memory, global_scores, global_maps):
    scores, maps = [], []
    start = time.perf_counter()
    for i in range(len(global_scores)):
        score = float(global_scores[i])
        # Max combines global and crop evidence. Calibration is AFTER aggregation.
        combined = np.asarray(global_maps[i], np.float32).copy()
        fg = cv2.resize(keep[i].astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST)
        for j, (x0, y0, x1, y1) in enumerate(crop_boxes(256, 256)):
            valid = cv2.resize(fg[y0:y1, x0:x1], (32, 32), interpolation=cv2.INTER_NEAREST).ravel()>0
            raw = np.zeros(1024, np.float32)
            if valid.any():
                raw[valid] = memory.search(features[i*4+j][valid])
            score = max(score, tail_score(raw))
            tile_map = cv2.resize(to_map(raw.reshape(32, 32)), (x1-x0, y1-y0), interpolation=cv2.INTER_LINEAR)
            combined[y0:y1, x0:x1] = np.maximum(combined[y0:y1, x0:x1], tile_map)
        scores.append(score)
        maps.append(combined)
    return np.asarray(scores, np.float32), np.asarray(maps, np.float32), time.perf_counter()-start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--categories', nargs='+', default=CATEGORIES)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--batch-size', type=int, default=24)
    args = parser.parse_args()
    limit_cpu_threads(4)
    torch.manual_seed(3407)
    torch.backends.cuda.matmul.allow_tf32 = False
    wrapper = OfflineDINO('dinov2_vits14', 'cuda', 448)
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for cat in args.categories:
        m = manifest(cat)
        cache = BASE/'cache'/cat
        clean = SSD/'cache/dinov2/clean'/cat
        ref, ref_meta = extract(wrapper.model, m['reference_pool'][:24], cache/'reference.npy', True, args.batch_size)
        cal, cal_meta = extract(wrapper.model, m['calibration'], cache/'calibration.npy', False, args.batch_size)
        test, test_meta = extract(wrapper.model, m['test'], cache/'test.npy', False, args.batch_size)
        ref_global = np.load(clean/'reference_last.npy', mmap_mode='r')
        keeps = {split: foreground_cache(cat, split, np.load(clean/f'{split}_last.npy', mmap_mode='r'))
                 for split in ['calibration', 'test']}
        for seed in args.seeds:
            out = BASE/'runs'/cat/f'8shot_seed{seed}'
            if (out/'metrics.json').exists():
                print('SKIP', cat, seed, flush=True)
                continue
            baseline = SSD/'runs/dino_last/clean'/cat/f'8shot_seed{seed}'
            with np.load(baseline/'predictions.npz') as b:
                bs, bm, bc = b['scores'], b['maps'], b['calibration_scores']
            # Baseline archives do not contain calibration maps: reconstruct ONLY
            # these maps with the unchanged baseline bank and raw FP32 features.
            from .run_dino import score_set
            global_ref = np.array(ref_global[seed*64:(seed+1)*64]).reshape(-1, 384)
            original_memory = Memory(global_ref)
            cal_global = np.load(clean/'calibration_last.npy', mmap_mode='r')
            check_scores, global_cal_maps, _, _ = score_set(cal_global, cal_global, original_memory)
            assert np.allclose(check_scores, bc, atol=2e-6), float(np.max(abs(check_scores-bc)))
            del original_memory
            crop_ref = np.array(ref[seed*256:(seed+1)*256]).reshape(-1, 384)
            memory = Memory(np.concatenate([global_ref, crop_ref], axis=0))
            torch.cuda.reset_peak_memory_stats()
            cs, cm, cal_s = score_crops(cal, keeps['calibration'], memory, bc, global_cal_maps)
            ts, tm, test_s = score_crops(test, keeps['test'], memory, bs, bm)
            reference_ids = [r['id'] for r in m['reference_pool'][seed*8:(seed+1)*8]]
            assert not set(reference_ids) & {r['id'] for r in m['calibration']+m['test']}
            metadata = dict(method='AnomalyDINO-global-plus-crops', category=cat,
                shot=8, seed=seed, corruption='clean', reference_ids=reference_ids,
                calibration_ids=[r['id'] for r in m['calibration']],
                crop_boxes_normalized=BOXES, crop_policy='fixed grid; no defect labels',
                foreground='projected original global PCA mask, nearest-neighbor',
                image_aggregation='max(global image score, four crop image scores)',
                map_aggregation='max of projected crop maps and global map',
                intervention='native-resolution crops AND expanded normal-view memory',
                image_threshold_source='64 normal images AFTER whole-image aggregation',
                pixel_threshold_source='normal calibration aggregate maps, 99.5th percentile',
                bank_vectors=len(memory.bank), bank_mb=memory.bank.numel()*4/1024**2,
                crop_feature_ms_per_image=test_meta['elapsed_s']/len(m['test'])*1000,
                crop_scoring_and_merge_ms_per_image=test_s/len(m['test'])*1000,
                baseline_global_feature_and_score_time_excluded=True,
                calibration_scoring_s=cal_s, memory_setup_s=memory.setup_s,
                peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2,
                code_sha256=code_hash,
                baseline_global_maps_precision='FP16 archive; local maps FP32 before merge')
            metrics, predictions, _ = evaluate(m['test'], ts, tm, cs, cm, metadata)
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out/'predictions.npz', scores=ts, maps=tm.astype(np.float16), calibration_scores=cs)
            records = [dict(r, score=float(s), prediction=int(p),
                       error=('FP' if p else 'FN') if p != r['label'] else 'correct')
                       for r, s, p in zip(m['test'], ts, predictions)]
            dump(out/'predictions.json', records)
            dump(out/'metrics.json', metrics)
            print('DONE', cat, seed, 'AUROC', metrics['image_auroc'],
                  'FPR', metrics['test_fpr'], 'FNR', metrics['test_fnr'], flush=True)
            del memory


if __name__ == '__main__':
    main()
