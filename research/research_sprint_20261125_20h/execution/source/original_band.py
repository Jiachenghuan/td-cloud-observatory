from pathlib import Path
import bz2
import numpy as np
from reader import *
from c_grid import *
def band(self, objects, band, qlat, qlon):
    records = [o for o in objects if '_B%02d_' % band in o['key']]
    assert records
    n = len(qlat)
    values = np.full(n, np.nan, dtype=np.float32)
    valid = np.zeros(n, bool)
    epochs = np.full(n, np.nan)
    heads = []
    calibration = []
    base = None
    row = None
    col = None
    geom = None
    strips = []
    for o in records:
        self.check()
        p = Path(o['path'])
        assert p.stat().st_size == (o['downloaded_prefix_bytes'] if o.get('required_window_prefix_complete') else o['size_bytes'])
        _, info = parse_header(p)
        assert info['band'] == band and info['bits_per_pixel'] == 16 and (info['compression_flag'] == 0)
        assert info['area'] == 'FLDK' and (not info['operation_flag_decoded']['flag_invalid']) and (not info['operation_flag_decoded']['test_operation'])
        assert info['navigation_rotation_urad'] == 0 and all((s['column_shift'] == s['line_shift'] == 0 for s in info['navigation_shifts'])), 'Nonzero correction not implemented; no silent navigation claim'
        if base is None:
            base = info['projection']
            row, col, visible = lonlat_native(qlon, qlat, base)
            geom = visible.copy()
            native_lon, native_lat = native_lonlat(np.rint(row), np.rint(col), base)
            qx, qy = laea(qlat, qlon, self.lat0, self.lon0)
            nx, ny = laea(native_lat, native_lon, self.lat0, self.lon0)
            distance = np.hypot(qx - nx, qy - ny)
            geom &= np.isfinite(distance) & (distance <= 3.5)
            backlon, backlat = native_lonlat(row, col, base)
            naverr = float(max(np.nanmax(np.abs((backlon - qlon + 180) % 360 - 180)), np.nanmax(np.abs(backlat - qlat))))
            assert naverr < 1e-06
        assert base == info['projection']
        nr, nc = info['shape']
        start = info['first_line_1based'] - 1
        inside = geom & (np.floor(row) >= start) & (np.floor(row) + 1 < start + nr) & (np.floor(col) >= 0) & (np.floor(col) + 1 < nc)
        r0 = max(start, int(np.floor(row.min())))
        r1 = min(start + nr, int(np.floor(row.max())) + 2)
        c0 = max(0, int(np.floor(col.min())))
        c1 = min(nc, int(np.floor(col.max())) + 2)
        prefix = bool(o.get('required_window_prefix_complete'))
        read_rows = r1 - start if prefix else nr
        if prefix:
            assert start == 0 and info['segment_total'] == 1 and (o['native_row_stop_exclusive'] >= r1)
        expected = info['header_bytes'] + 2 * read_rows * nc
        with bz2.open(p, 'rb') as f:
            raw = f.read(expected if prefix else 100000001)
        assert len(raw) == expected and len(raw) < 100000000
        counts = np.frombuffer(raw, dtype=info['endian'] + 'u2', count=read_rows * nc, offset=info['header_bytes']).reshape(read_rows, nc)[r0 - start:r1 - start, c0:c1].copy()
        del raw
        rad, tb, ok, cal = counts_to_fields(counts, info)
        del counts, rad
        ok &= (tb > 0) & (tb <= 350)
        records = info['line_time_records']
        local_lines = np.array([t['line'] for t in records])
        local_mjd = np.array([t['MJD'] for t in records])
        assert len(local_lines) >= 2 and np.all(np.diff(local_lines) > 0)
        for j in np.flatnonzero(np.diff(local_mjd) < 0):
            assert info['segment_total'] == 1 and nr == 5500 and (local_lines[j] % 550 == 0) and (local_lines[j + 1] == local_lines[j] + 1), 'Unexplained clock reversal outside original whole-disk scan boundary'
        assert local_lines.min() >= info['first_line_1based'] and local_lines.max() <= info['first_line_1based'] + nr - 1
        assert local_mjd.min() >= info['observation_start_MJD'] - 1e-08 and local_mjd.max() <= info['observation_end_MJD'] + 1e-08
        heads.append(info)
        calibration.append(dict(segment=info['segment_sequence'], **cal))
        strips.append((r0, r1, c0, c1, tb, ok))
    r0 = min((s[0] for s in strips))
    r1 = max((s[1] for s in strips))
    c0 = min((s[2] for s in strips))
    c1 = max((s[3] for s in strips))
    mosaic = np.full((r1 - r0, c1 - c0), np.nan, np.float32)
    mask = np.zeros(mosaic.shape, bool)
    for a, b, c, d, tb, ok in strips:
        mosaic[a - r0:b - r0, c - c0:d - c0] = tb
        mask[a - r0:b - r0, c - c0:d - c0] = ok
    del strips
    mapped, good = bilinear_masked(mosaic, mask, row - r0, col - c0)
    del mosaic, mask
    line_records = {}
    for h in heads:
        for rec in h['line_time_records']:
            key = rec['line']
            if key in line_records:
                assert abs(line_records[key] - rec['MJD']) < 1e-08
            line_records[key] = rec['MJD']
    lines = np.array(sorted(line_records))
    mjd = np.array([line_records[i] for i in lines])
    assert len(lines) >= 2
    jumps = []
    for i in np.flatnonzero(np.diff(mjd) < 0):
        left = [h for h in heads if h['first_line_1based'] + h['shape'][0] - 1 == lines[i]]
        right = [h for h in heads if h['first_line_1based'] == lines[i + 1]]
        assert lines[i + 1] == lines[i] + 1
        if len(left) == len(right) == 1:
            assert abs(mjd[i] - left[0]['observation_end_MJD']) < 1e-08 and abs(mjd[i + 1] - right[0]['observation_start_MJD']) < 1e-08
            evidence = 'Two original segment endpoint records equal their own observation_end/start headers'
        else:
            assert len(heads) == 1 and heads[0]['segment_total'] == 1 and (heads[0]['shape'][0] == 5500) and (lines[i] % 550 == 0)
            assert min(mjd[i], mjd[i + 1]) >= heads[0]['observation_start_MJD'] - 1e-08 and max(mjd[i], mjd[i + 1]) <= heads[0]['observation_end_MJD'] + 1e-08
            evidence = 'Original whole-disk S0101 row records at internal550row scan boundary, both inside original full-scan header range; not separate segment headers'
        jumps.append(dict(left_line=int(lines[i]), right_line=int(lines[i + 1]), left_epoch=float((mjd[i] - 40587) * 86400), right_epoch=float((mjd[i + 1] - 40587) * 86400), jump_seconds=float((mjd[i + 1] - mjd[i]) * 86400), real_source_clock_support=evidence, no_sorting_retiming_or_nominal_fill=True))
    clock = (row + 1 >= lines.min()) & (row + 1 <= lines.max())
    epochs[clock] = (np.interp(row[clock] + 1, lines, mjd) - 40587.0) * 86400.0
    values = mapped
    valid = geom & good & clock & np.isfinite(mapped) & (mapped > 0) & (mapped <= 350)
    values[~valid] = np.nan
    return (values, valid, epochs, dict(band=band, headers=heads, calibration=calibration, projection=base, geometry_distance_km_quantiles=np.quantile(distance[np.isfinite(distance)], [0, 0.5, 0.95, 1]).tolist(), navigation_roundtrip_max_degrees=naverr, line_table_range=[int(lines.min()), int(lines.max())], line_table_epoch_range=[float((mjd.min() - 40587) * 86400), float((mjd.max() - 40587) * 86400)], sample_row_range=[float(row.min() + 1), float(row.max() + 1)], clock_supported_fraction=float(clock.mean()), valid_fraction=float(valid.mean()), time_records_checked_within_original_header_ranges=True, cross_segment_real_clock_jumps=jumps, boundary_bilinear_time_approximation='Fractional-row line-table interpolation retains real intersegment or whole-disk internal scan jumps; time-weighted approximation for boundary mixed pixels, not exact detector instant; no MJD sorting or nominal-time fill'))
