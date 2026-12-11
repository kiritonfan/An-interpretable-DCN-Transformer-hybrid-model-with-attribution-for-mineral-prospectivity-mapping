"""Generate global DeepLIFT attribution maps for valid study-area windows."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import visualize_deeplift_attribution_map as source

REQUESTED_EXTRA_CHANNELS = {
    'CaO': 8,
    'SiO2': 28,
    'Co': 10,
    'Be': 6,
    'Mn': 20,
    'Fe2O3': 14,
    'K2O': 16,
}
GLOBAL_CHANNELS = list(dict.fromkeys(
    [*source.CHANNELS_TO_PLOT, *REQUESTED_EXTRA_CHANNELS.values()]
))


def export_global_attribution_csv(data_dir, output_path, maps):
    finite_mask = np.isfinite(next(iter(maps.values())))
    rows, cols = np.where(finite_mask)
    x, y = cols, rows
    x_path = data_dir / 'New_data/coordinate/XX.tif'
    y_path = data_dir / 'New_data/coordinate/YY.tif'
    if x_path.is_file() and y_path.is_file():
        from PIL import Image

        with Image.open(x_path) as image:
            xx = np.asarray(image)
        with Image.open(y_path) as image:
            yy = np.asarray(image)
        if xx.shape == yy.shape == finite_mask.shape:
            x, y = xx[rows, cols], yy[rows, cols]

    columns = {'X': x, 'Y': y, 'row': rows, 'col': cols}
    aliases = {39: 'Strata', 40: 'Faults', 41: 'Granite'}
    for ch, attribution_map in maps.items():
        if attribution_map.shape != finite_mask.shape or not np.array_equal(
                np.isfinite(attribution_map), finite_mask):
            raise ValueError(f'Global attribution mask mismatch for channel {ch}.')
        name = aliases.get(ch, source.CHANNEL_NAMES[ch])
        columns[f'deeplift_global_raw_{name}'] = attribution_map[rows, cols]
    pd.DataFrame(columns).to_csv(output_path, index=False, encoding='utf-8-sig',
                                 float_format='%.12g')


def compute_global_maps(model, data, domain_mask, baseline, channels, batch_size, device):
    from captum.attr import DeepLift

    half = source.WINDOW_HALF
    height, width, feature_count = data.shape
    center_mask = domain_mask[half:height - half, half:width - half]
    center_rows, center_cols = np.where(center_mask)
    rows, cols = center_rows + half, center_cols + half
    maps = {ch: np.zeros((height, width), dtype=np.float64) for ch in channels}
    coverage = np.zeros((height, width), dtype=np.uint32)
    explainer = DeepLift(model)
    baseline_sum = 0.0
    input_probability_sum = 0.0
    total_attr_sum = 0.0
    total_delta = 0.0
    total_abs_window_error = 0.0
    max_abs_window_error = 0.0
    window_count = 0
    for start in tqdm(range(0, len(rows), batch_size), desc='Global DeepLIFT'):
        stop = min(start + batch_size, len(rows))
        r, c = rows[start:stop], cols[start:stop]
        windows = np.stack([
            data[y - half:y + half + 1, x - half:x + half + 1]
            for y, x in zip(r, c)
        ])
        inputs = torch.from_numpy(windows).permute(0, 3, 1, 2).contiguous().to(device)
        reference_batch = baseline.expand(len(r), -1, -1, -1).clone()
        domain_patches = np.stack([
            domain_mask[y - half:y + half + 1, x - half:x + half + 1]
            for y, x in zip(r, c)
        ])
        domain_patches = torch.from_numpy(domain_patches).to(device=device, dtype=torch.bool)
        reference_batch = torch.where(~domain_patches[:, None], inputs.detach(), reference_batch)
        with torch.no_grad():
            reference_probabilities = model(reference_batch).detach().cpu().numpy().astype(np.float64)
        attrs = explainer.attribute(inputs.requires_grad_(True), baselines=reference_batch).detach()
        with torch.no_grad():
            probabilities = model(inputs).detach().cpu().numpy().astype(np.float64)
        attr_np = attrs.cpu().numpy().astype(np.float64, copy=False)
        if not (np.isfinite(probabilities).all() and np.isfinite(attr_np).all()):
            raise ValueError(f'Non-finite output or DeepLIFT attribution in batch starting at {start}.')

        per_window_sums = attr_np.sum(axis=(1, 2, 3), dtype=np.float64)
        per_window_delta = probabilities - reference_probabilities
        errors = np.abs(per_window_sums - per_window_delta)
        total_attr_sum += float(per_window_sums.sum())
        total_delta += float(per_window_delta.sum())
        input_probability_sum += float(probabilities.sum())
        baseline_sum += float(reference_probabilities.sum())
        total_abs_window_error += float(errors.sum())
        max_abs_window_error = max(max_abs_window_error, float(errors.max(initial=0.0)))
        window_count += len(r)

        for dy in range(2 * half + 1):
            target_rows = r - half + dy
            for dx in range(2 * half + 1):
                target_cols = c - half + dx
                np.add.at(coverage, (target_rows, target_cols), 1)
                for ch in channels:
                    maps[ch][target_rows, target_cols] += attr_np[:, ch, dy, dx]

    no_coverage = coverage == 0
    output_mask = no_coverage | ~domain_mask
    for attribution_map in maps.values():
        attribution_map[output_mask] = np.nan
    summary = {
        'target': 'sum of deposit probabilities over valid study-area window centers',
        'reference': 'checkpoint spatial mean of label-0 training windows; no-data pixels match their input value',
        'mean_reference_probability_per_window': baseline_sum / max(window_count, 1),
        'valid_windows': window_count,
        'study_area_pixels': int(domain_mask.sum()),
        'input_probability_sum': input_probability_sum,
        'reference_probability_sum': baseline_sum,
        'target_delta_sum': total_delta,
        'all_feature_deeplift_sum': total_attr_sum,
        'global_completeness_abs_error': abs(total_attr_sum - total_delta),
        'global_completeness_relative_error': abs(total_attr_sum - total_delta) / max(abs(total_delta), 1e-12),
        'mean_per_window_abs_error': total_abs_window_error / max(window_count, 1),
        'max_per_window_abs_error': max_abs_window_error,
        'study_area_pixels_without_window_coverage': int((no_coverage & domain_mask).sum()),
    }
    return maps, coverage, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True,
                        help='Directory containing the input arrays.')
    parser.add_argument('--model-path', type=Path, required=True,
                        help='Path to the trained model checkpoint.')
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='Directory for generated attribution maps and summaries.')
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--clip-percentile', type=float, default=99.5,
                        help='Shared absolute-value percentile used only as the plot color limit.')
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if not 90 <= args.clip_percentile <= 100:
        parser.error('--clip-percentile must be between 90 and 100')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Output directory must be empty to avoid mixing runs.')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = args.batch_size or (128 if device.type == 'cuda' else 24)
    channels = GLOBAL_CHANNELS
    print(f'Device: {device}; batch size: {batch_size}')
    model = source.load_model(args.model_path, device)
    data, baseline = source.load_inputs(args.data_dir, device, model)
    raw_data = np.load(args.data_dir / 'Combined_array.npy', mmap_mode='r')
    domain_mask = np.isfinite(raw_data).all(axis=2) & ~np.all(raw_data == 0, axis=2)
    if domain_mask.shape != data.shape[:2]:
        raise ValueError('Derived study-area mask shape does not match the input raster.')
    maps, coverage, summary = compute_global_maps(
        model, data, domain_mask, baseline, channels, batch_size, device)

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'window_coverage_count.npy', coverage)
    aliases = {39: 'Strata', 40: 'Faults', 41: 'Granite'}
    for ch, attribution_map in maps.items():
        np.save(out / f'deeplift_global_raw_ch{ch:02d}_{source.CHANNEL_NAMES[ch]}.npy', attribution_map)
    export_global_attribution_csv(
        args.data_dir, out / 'deeplift_global_attribution_map.csv', maps)

    finite_values = np.concatenate([np.abs(arr[np.isfinite(arr)]) for arr in maps.values()])
    color_limit = max(float(np.percentile(finite_values, args.clip_percentile)), 1e-30)
    summary['shared_color_limit'] = color_limit
    summary['shared_color_limit_percentile'] = args.clip_percentile
    summary['visualization'] = 'raw signed global DeepLIFT sums; no spatial smoothing or per-channel scaling'
    summary['scaler_source'] = model.preprocessing_source
    summary['baseline_source'] = 'checkpoint model_state_dict attribution_network.reference_input'
    summary['caveat'] = ('The global completeness check includes all input channels. Captum DeepLift '
                         'uses DeepLIFT rules on supported modules; unsupported model operations '
                         'may follow ordinary gradients.')
    (out / 'global_completeness_summary.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')

    totals = []
    cmap = 'RdBu_r'
    for ch, attribution_map in maps.items():
        finite = attribution_map[np.isfinite(attribution_map)]
        totals.append({
            'channel_index': ch,
            'channel': source.CHANNEL_NAMES[ch],
            'global_signed_contribution': float(finite.sum(dtype=np.float64)),
            'global_absolute_contribution': float(np.abs(finite).sum(dtype=np.float64)),
            'max_positive_pixel_contribution': float(finite.max()),
            'min_negative_pixel_contribution': float(finite.min()),
        })
        fig, ax = plt.subplots(figsize=(9, 7.5), facecolor='white')
        im = ax.imshow(attribution_map, cmap=cmap, vmin=-color_limit, vmax=color_limit,
                       interpolation='nearest', origin='upper')
        cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cbar.set_label('DeepLIFT contribution to sum of all valid-window probabilities')
        ax.set(xlabel='Column (pixel)', ylabel='Row (pixel)')
        ax.set_title(f'Global DeepLIFT Attribution: {aliases.get(ch, source.CHANNEL_NAMES[ch])}\n'
                     'Raw signed contribution; shared color scale across channels')
        fig.savefig(out / f'deeplift_global_map_ch{ch:02d}_{source.CHANNEL_NAMES[ch]}.png',
                    dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig)

    pd.DataFrame(totals).to_csv(out / 'global_channel_contributions.csv',
                                index=False, encoding='utf-8-sig')
    print(f"Global completeness abs error: {summary['global_completeness_abs_error']:.6g}; "
          f"relative error: {summary['global_completeness_relative_error']:.3%}")
    print(f'Saved {len(maps)} global DeepLIFT maps.')


if __name__ == '__main__':
    main()
