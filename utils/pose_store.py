"""
One-file storage of a pose set (replaces the per-clip <clip>_alphapose_tracked_person.json + <clip>.npz files).

A pose set directory used to hold <split>/<clip>_alphapose_tracked_person.json (what STG-NF reads; keypoints rounded
to 0.001, detector score to 0.0001) and <split>/<clip>.npz (the same people as float32 arrays plus boxes and flags).
The store keeps everything in <set>/poses.npz, losslessly:

- the per-row npz arrays of all clips of a split are concatenated (float arrays byte-shuffled, then deflated);
- the JSON is not stored when it is exactly what annotation/pose.py writes from the npz (track key str(id), frame key
  '%04d', keypoints round(float(v), 3), score round(float(s), 4)); otherwise it is stored as integers in units of
  10^-d when every value is an exact decimal with d digits, else as float64;
- a set made by dropping rows of another set (annotation/filter_set.py) is stored as a bit mask over that set's rows
  ("base"); the base set must then be kept.

pack() verifies the store against the files before writing it: every npz array (values and dtype) and every JSON
dict (keys and float values) must come back identical. Readers below accept the old file paths, so a script works
the same whether the per-clip files or only the store exist:

    listdir(split_dir), exists(path), load_npz(path), load_json(path), clip_tracks(json_path)

Command line:
    python -m utils.pose_store pack  <set_dir> [<set_dir> ...] [--base <set_dir>]   # write <set>/poses.npz
    python -m utils.pose_store check <set_dir> ...     # compare the store with the per-clip files
    python -m utils.pose_store clean <set_dir> ...     # delete the per-clip files (only after a passing check)
    python -m utils.pose_store unpack <set_dir> ...    # write the per-clip files back from the store
Writers (annotation/pose.py, filter_set.py, ...) call prepare_write(set) before and finish(set) after writing files.
Only numpy and orjson are needed (both environments have them).
"""
import argparse
import json
import os
import sys
import zipfile

import numpy as np

try:
    import orjson

    def _loads(b):
        return orjson.loads(b)

    def _dumps(o):
        return orjson.dumps(o)
except ImportError:  # pragma: no cover
    def _loads(b):
        return json.loads(b)

    def _dumps(o):
        return json.dumps(o, separators=(',', ':')).encode()

STORE = 'poses.npz'
SUFFIX = '_alphapose_tracked_person.json'
VERSION = 1


# ----------------------------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------------------------

def _split_path(path):
    """'<set>/<split>[/<leaf>]' -> (set_dir, split, leaf or ''). The split directory need not exist."""
    p = os.path.normpath(path)
    if p.endswith('.npz') or p.endswith('.json'):
        d, leaf = os.path.split(p)
    else:
        d, leaf = p, ''
    set_dir, split = os.path.split(d)
    return set_dir, split, leaf


def _store_file(set_dir):
    return os.path.join(set_dir, STORE)


_OPEN = {}   # absolute set dir -> _Store


def _store(set_dir):
    key = os.path.abspath(set_dir)
    st = _OPEN.get(key)
    f = _store_file(set_dir)
    if st is None or st.mtime != os.path.getmtime(f):
        st = _OPEN[key] = _Store(set_dir)
    return st


def has_store(set_dir):
    return os.path.isfile(_store_file(set_dir))


def _from_store(path):
    """The store that should serve this path: the per-clip file/dir is missing and the set has a store."""
    set_dir, split, leaf = _split_path(path)
    if not has_store(set_dir):
        return None
    if os.environ.get('POSE_STORE_PREFER') == '1':   # tests: serve from the store even when the files exist
        pass
    elif leaf:
        if os.path.exists(path):
            return None
    elif os.path.isdir(path) and any(f.endswith('.npz') or f.endswith('.json') for f in os.listdir(path)):
        return None
    st = _store(set_dir)
    return st if split in st.splits else None


# ----------------------------------------------------------------------------------------------
# Public readers (old paths work with or without the per-clip files)
# ----------------------------------------------------------------------------------------------

def listdir(split_dir):
    st = _from_store(split_dir)
    if st is None:
        return os.listdir(split_dir)
    _, split, _ = _split_path(split_dir)
    sp = st.splits[split]
    return sorted([c + SUFFIX for c in sp['json_clips']] + [c + '.npz' for c in sp['npz_clips']])


def exists(path):
    if os.path.exists(path):
        return True
    st = _from_store(path)
    if st is None:
        return False
    _, split, leaf = _split_path(path)
    if not leaf:
        return True
    sp = st.splits[split]
    if leaf.endswith(SUFFIX):
        return leaf[:-len(SUFFIX)] in sp['json_index']
    return leaf.endswith('.npz') and leaf[:-4] in sp['npz_index']


def load_npz(path):
    """dict of the arrays of <set>/<split>/<clip>.npz (like dict(np.load(path)))."""
    st = _from_store(path)
    if st is None:
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    _, split, leaf = _split_path(path)
    return st.npz_clip(split, leaf[:-4])


def load_json(path):
    """The dict of <set>/<split>/<clip>_alphapose_tracked_person.json."""
    st = _from_store(path)
    if st is None:
        with open(path, 'rb') as f:
            return _loads(f.read())
    _, split, leaf = _split_path(path)
    return st.json_clip(split, leaf[:-len(SUFFIX)])


def clip_tracks(path):
    """STG-NF fast path: the people of one JSON clip as utils.pose_utils.person_track would return them,
    [(track key, poses [n, K, 3] float64, scores [n] float64, frame keys sorted numerically)], track keys sorted by int.
    Bit-identical to parsing the JSON (checked by pack)."""
    st = _from_store(path)
    if st is None:
        return None
    _, split, leaf = _split_path(path)
    return st.tracks(split, leaf[:-len(SUFFIX)])


# ----------------------------------------------------------------------------------------------
# Encoding
# ----------------------------------------------------------------------------------------------

def _enc(a):
    """Array -> (bytes-like array to store, descriptor). Floats are byte-shuffled (much better deflate)."""
    a = np.ascontiguousarray(a)
    d = {'dtype': a.dtype.str, 'shape': list(a.shape)}
    if a.dtype.kind == 'f' and a.size:
        d['enc'] = 'shuffle'
        return a.view(np.uint8).reshape(-1, a.dtype.itemsize).T.copy(), d
    if a.dtype.kind in 'iu' and a.ndim >= 1 and a.size:
        # delta along the first axis: frames, ids and quantized coordinates change little from row to row
        d['enc'] = 'delta'
        w = a.astype(np.int64)
        out = np.empty_like(w)
        out[:1] = w[:1]
        out[1:] = w[1:] - w[:-1]
        return out, d
    d['enc'] = 'raw'
    return a, d


def _dec(b, d):
    dt = np.dtype(d['dtype'])
    shape = tuple(d['shape'])
    if d['enc'] == 'shuffle':
        return b.T.copy().view(dt).reshape(shape)
    if d['enc'] == 'delta':
        return np.cumsum(b, axis=0, dtype=np.int64).astype(dt).reshape(shape)
    return b.reshape(shape).astype(dt, copy=False)


def _exact_decimals(v, max_digits=8):
    """Smallest d such that every value v == q / 10^d with integer q (as float64 division), or None."""
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return 0
    if not np.all(np.isfinite(v)):
        return None
    for d in range(0, max_digits + 1):
        s = 10.0 ** d
        q = np.rint(v * s)
        if np.abs(q).max() < 2 ** 52 and np.array_equal(q / s, v):
            return d
    return None


# ----------------------------------------------------------------------------------------------
# JSON <-> rows
# ----------------------------------------------------------------------------------------------

def _row_fields(clip):
    return ['scores' if 'scores' in row else ('score' if 'score' in row else None)
            for frames in clip.values() for row in frames.values()]


def _json_rows(clip):
    """A JSON clip dict -> rows (track keys, frame keys, keypoints list, scores list, score field name)."""
    tk, fk, kp, sc, fields = [], [], [], [], set()
    for t, frames in clip.items():
        if not isinstance(frames, dict):
            raise ValueError('track %r is not a dict' % t)
        for k, row in frames.items():
            extra = set(row) - {'keypoints', 'scores', 'score'}
            if extra:
                raise ValueError('unexpected JSON fields %s' % sorted(extra))
            f = 'scores' if 'scores' in row else ('score' if 'score' in row else None)
            fields.add(f)
            tk.append(t)
            fk.append(k)
            kp.append(row['keypoints'])
            sc.append(row[f] if f else 0.0)
    return tk, fk, kp, sc, fields


def _json_from_npz(t, rows=None):
    """The JSON annotation/pose.py writes for these npz rows."""
    frame, tid, kps, score = t['frame'], t['track_id'], t['keypoints'], t['score']
    out = {}
    if len(frame) == 0:
        return out
    q = np.rint(kps.reshape(len(kps), -1).astype(np.float64) * 1000.0) / 1000.0   # == round(float(v), 3) for float32
    for i in np.argsort(frame, kind='stable'):
        out.setdefault(str(int(tid[i])), {})['%04d' % int(frame[i])] = {
            'keypoints': q[i].tolist(), 'scores': round(float(score[i]), 4)}
    return out


# ----------------------------------------------------------------------------------------------
# The store
# ----------------------------------------------------------------------------------------------

class _Store:
    def __init__(self, set_dir):
        self.set_dir = set_dir
        self.mtime = os.path.getmtime(_store_file(set_dir))
        self.z = np.load(_store_file(set_dir), allow_pickle=False)
        self.meta = json.loads(bytes(self.z['meta']).decode())
        self.base = None
        if self.meta.get('base'):
            self.base = _store(os.path.normpath(os.path.join(set_dir, self.meta['base'])))
        self.splits = self.meta['splits']
        for sp in self.splits.values():
            sp['json_index'] = {c: i for i, c in enumerate(sp['json_clips'])}
            sp['npz_index'] = {c: i for i, c in enumerate(sp['npz_clips'])}
        self._rows = {}
        self._jrows = {}
        self._scalars = {}

    def close(self):
        self.z.close()
        if self.base is not None:
            self.base.close()

    def _arr(self, split, name):
        d = self.splits[split]['arrays'][name]
        return _dec(self.z[split + '|' + name], d)

    # npz rows of a split: (fields dict, offsets per npz clip)
    def rows(self, split):
        if split in self._rows:
            return self._rows[split]
        sp = self.splits[split]
        if self.base is not None:
            bf, boff = self.base.rows(split)
            keep = np.unpackbits(self.z[split + '|keep'], count=int(boff[-1])).astype(bool)
            fields = {k: v[keep] for k, v in bf.items()}
            counts = np.add.reduceat(keep.astype(np.int64), boff[:-1]) if len(boff) > 1 else np.zeros(0, np.int64)
            counts[np.diff(boff) == 0] = 0
            # the derived set has the same clips as its base, in the same order
            off = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        else:
            fields = {k: self._arr(split, 'npz:' + k) for k in sp['npz_fields'] if k not in sp.get('npz_scalars', [])}
            off = self._arr(split, 'npz_off')
        self._rows[split] = (fields, off)
        return self._rows[split]

    def npz_clip(self, split, clip):
        sp = self.splits[split]
        i = sp['npz_index'][clip]
        fields, off = self.rows(split)
        sc = sp.get('npz_scalars', [])
        if sc and split not in self._scalars:
            self._scalars[split] = {k: self._arr(split, 'npzs:' + k) for k in sc}
        return {k: (self._scalars[split][k][i].copy() if k in sc else fields[k][off[i]:off[i + 1]].copy())
                for k in sp['npz_fields']}

    # JSON rows of a split stored separately ('stored' mode)
    def jrows(self, split):
        if split not in self._jrows:
            sp = self.splits[split]
            j = sp['json']
            r = {'off': self._arr(split, 'j_off')}
            for k in ('track', 'frame'):
                if j[k + '_fmt'] == 'raw':
                    r[k] = self.z[split + '|j_' + k]
                else:
                    r[k] = self._arr(split, 'j_' + k)
            if j['score_field'] == 'mixed':
                r['sfield'] = self._arr(split, 'j_sfield')
            for k in ('kp', 'score'):
                v = self._arr(split, 'j_' + k)
                dgt = j[k + '_digits']
                r[k] = v if dgt is None else v.astype(np.float64) / (10.0 ** dgt)
            self._jrows[split] = r
        return self._jrows[split]

    def _json_arrays(self, split, clip):
        """(track keys, frame keys, keypoints float64 [n, L], scores float64 [n], score field) of one JSON clip."""
        sp = self.splits[split]
        j = sp['json']
        if j['mode'] == 'from_npz':
            t = self.npz_clip(split, clip)
            frame, tid = t['frame'], t['track_id']
            o = np.argsort(frame, kind='stable')
            tk = [str(int(v)) for v in tid[o]]
            fk = ['%04d' % int(v) for v in frame[o]]
            kp = np.rint(t['keypoints'][o].reshape(len(o), int(np.prod(t['keypoints'].shape[1:]))).astype(np.float64) * 1000.0) / 1000.0
            sc = np.array([round(float(v), 4) for v in t['score'][o]], dtype=np.float64)
            # later rows with the same (track, frame) overwrite earlier ones, as dict.setdefault(...)[key] = ... does
            return tk, fk, kp, sc, 'scores'
        r = self.jrows(split)
        i = sp['json_index'][clip]
        a, b = r['off'][i], r['off'][i + 1]
        tk = [str(v) for v in r['track'][a:b]] if j['track_fmt'] == 'raw' else [str(int(v)) for v in r['track'][a:b]]
        fk = [str(v) for v in r['frame'][a:b]] if j['frame_fmt'] == 'raw' else \
            [j['frame_fmt'] % int(v) for v in r['frame'][a:b]]
        if j['score_field'] == 'mixed':
            names = [None, 'scores', 'score']
            return tk, fk, r['kp'][a:b], r['score'][a:b], [names[v] for v in r['sfield'][a:b]]
        return tk, fk, r['kp'][a:b], r['score'][a:b], j['score_field']

    def json_clip(self, split, clip):
        tk, fk, kp, sc, field = self._json_arrays(split, clip)
        out = {}
        kpl = kp.tolist()
        scl = sc.tolist()
        for i in range(len(tk)):
            row = {'keypoints': kpl[i]}
            f = field[i] if isinstance(field, list) else field
            if f:
                row[f] = scl[i]
            out.setdefault(tk[i], {})[fk[i]] = row
        return out

    def tracks(self, split, clip):
        """As utils.pose_utils.person_track over the tracks of the JSON clip, without building the dict."""
        tk, fk, kp, sc, field = self._json_arrays(split, clip)
        if isinstance(field, list):   # rows without a score field read as NaN in person_track
            sc = np.where([f is None for f in field], np.nan, sc) if len(field) else sc
        elif not field:
            sc = np.full(len(tk), np.nan)
        n = len(tk)
        if n == 0:
            return []
        tk_a = np.array(tk)
        fk_a = np.array(fk)
        # a dict keeps the last row of a duplicated (track, frame) key; the stable sorts below keep row order
        out = []
        for t in sorted(set(tk), key=int):
            idx = np.flatnonzero(tk_a == t)
            keys = fk_a[idx]
            # unique keys, last occurrence wins (dict semantics)
            _, last = np.unique(keys[::-1], return_index=True)
            idx = idx[::-1][np.sort(last)][::-1]
            keys = fk_a[idx]
            o = np.argsort(keys, kind='stable')          # string order of the keys, as sorted(dict.keys())
            idx = idx[o]
            poses = kp[idx].reshape(len(idx), -1, 3).astype(np.float64)
            scores = sc[idx].astype(np.float64)
            keys_num = np.array(sorted(int(k) for k in keys), dtype=np.int64)
            out.append((t, poses, scores, keys_num))
        return out


# ----------------------------------------------------------------------------------------------
# Packing
# ----------------------------------------------------------------------------------------------

def _set_splits(set_dir):
    return sorted(d for d in os.listdir(set_dir) if os.path.isdir(os.path.join(set_dir, d)) and
                  any(f.endswith('.npz') or f.endswith(SUFFIX) for f in os.listdir(os.path.join(set_dir, d))))


def _read_split_files(split_dir):
    files = os.listdir(split_dir)
    npz_clips = sorted(f[:-4] for f in files if f.endswith('.npz'))
    json_clips = sorted(f[:-len(SUFFIX)] for f in files if f.endswith(SUFFIX))
    npz = {}
    for c in npz_clips:
        with np.load(os.path.join(split_dir, c + '.npz')) as z:
            npz[c] = {k: z[k] for k in z.files}
    js = {}
    for c in json_clips:
        with open(os.path.join(split_dir, c + SUFFIX), 'rb') as f:
            js[c] = _loads(f.read())
    return npz_clips, json_clips, npz, js


def _npz_fields(npz):
    fields = None
    for c, t in npz.items():
        ks = list(t.keys())
        if fields is None:
            fields = ks
        if ks != fields:
            raise ValueError('npz files have different fields: %s vs %s (%s)' % (fields, ks, c))
        n = {len(v) for v in t.values() if v.ndim}
        if len(n) > 1:
            raise ValueError('npz %s has arrays that are not one row per person' % c)
    fields = fields or []
    scalars = sorted({k for t in npz.values() for k in fields if t[k].ndim == 0})
    for c, t in npz.items():
        if any(t[k].ndim != 0 for k in scalars):
            raise ValueError('npz %s: a field is a scalar in some clips only' % c)
    return fields, scalars


def _same_json(a, b):
    """Exact equality of two JSON dicts (keys, structure and float values)."""
    return a == b


def _pack_split(split_dir, base_store=None, split=None, log=print):
    npz_clips, json_clips, npz, js = _read_split_files(split_dir)
    arrays, meta = {}, {'npz_clips': npz_clips, 'json_clips': json_clips}
    fields, scalars = _npz_fields(npz)
    meta['npz_fields'] = fields
    meta['npz_scalars'] = scalars
    rowf = [k for k in fields if k not in scalars]
    meta.setdefault('arrays', {})
    for k in scalars:   # one value per clip, stored by the set itself (also when it is a mask over a base set)
        b, d = _enc(np.stack([npz[c][k] for c in npz_clips]))
        arrays['npzs:' + k], meta['arrays']['npzs:' + k] = b, d
    # ---- npz rows
    derived = False
    if base_store is not None and split in base_store.splits and npz_clips:
        bsp = base_store.splits[split]
        bf, boff = base_store.rows(split)
        if bsp['npz_clips'] == npz_clips and bsp['npz_fields'] == fields and json_clips == bsp['json_clips']:
            keep = np.zeros(int(boff[-1]), bool)
            ok = True
            for i, c in enumerate(npz_clips):
                b = {k: bf[k][boff[i]:boff[i + 1]] for k in rowf}
                t = npz[c]
                key_b = b['frame'].astype(np.int64) * (1 << 32) + b['track_id'].astype(np.int64)
                key_t = t['frame'].astype(np.int64) * (1 << 32) + t['track_id'].astype(np.int64)
                m = np.isin(key_b, key_t)
                sel = {k: v[m] for k, v in b.items()}
                if not all(np.array_equal(sel[k], t[k]) and sel[k].dtype == t[k].dtype for k in rowf):
                    ok = False
                    break
                keep[boff[i]:boff[i + 1]] = m
            if ok:
                derived = True
                arrays['keep'] = np.packbits(keep)
                meta['derived_rows'] = int(keep.sum())
    if not derived:
        off = np.cumsum([0] + [len(npz[c][rowf[0]]) if rowf else 0 for c in npz_clips]).astype(np.int64)
        b, d = _enc(off)
        arrays['npz_off'], meta['arrays']['npz_off'] = b, d
        for k in rowf:
            v = np.concatenate([npz[c][k] for c in npz_clips]) if npz_clips else np.zeros(0)
            b, d = _enc(v)
            arrays['npz:' + k], meta['arrays']['npz:' + k] = b, d
    meta.setdefault('arrays', {})
    # ---- JSON
    if json_clips and set(json_clips) <= set(npz_clips) and \
            {'frame', 'track_id', 'keypoints', 'score'} <= set(fields) and \
            all(_same_json(_json_from_npz(npz[c]), js[c]) for c in json_clips):
        meta['json'] = {'mode': 'from_npz'}
    elif derived:
        raise ValueError('derived set whose JSON is not the JSON of its npz')
    else:
        tk, fk, kp, sc, fields_seen, off = [], [], [], [], set(), [0]
        for c in json_clips:
            a, b_, k_, s_, f_ = _json_rows(js[c])
            tk += a
            fk += b_
            kp += k_
            sc += s_
            fields_seen |= f_
            off.append(len(tk))
        sfield = None
        if len(fields_seen) > 1:
            names = [None, 'scores', 'score']
            sfield = np.array([names.index(f) for c in json_clips for f in _row_fields(js[c])], dtype=np.uint8)
        lens = {len(k) for k in kp}
        if len(lens) > 1:
            raise ValueError('keypoint lists of different lengths %s' % lens)
        j = {'mode': 'stored', 'score_field': 'mixed' if sfield is not None else
             (next(iter(fields_seen)) if fields_seen else 'scores')}
        if sfield is not None:
            arrays['j_sfield'], meta['arrays']['j_sfield'] = sfield, {'dtype': '|u1', 'shape': [len(sfield)], 'enc': 'raw'}
        b, d = _enc(np.array(off, dtype=np.int64))
        arrays['j_off'], meta['arrays']['j_off'] = b, d
        try:
            ti = [int(t) for t in tk]
            ok_t = all(str(v) == t for v, t in zip(ti, tk))
        except ValueError:
            ok_t = False
        if ok_t:
            j['track_fmt'] = 'int'
            b, d = _enc(np.array(ti, dtype=np.int64))
            arrays['j_track'], meta['arrays']['j_track'] = b, d
        else:
            j['track_fmt'] = 'raw'
            arrays['j_track'] = np.array(tk)
        fmt = None
        try:
            fi = [int(k) for k in fk]
            for cand in ('%04d', '%d', '%06d', '%05d'):
                if all(cand % v == k for v, k in zip(fi, fk)):
                    fmt = cand
                    break
        except ValueError:
            pass
        if fmt:
            j['frame_fmt'] = fmt
            b, d = _enc(np.array(fi, dtype=np.int64))
            arrays['j_frame'], meta['arrays']['j_frame'] = b, d
        else:
            j['frame_fmt'] = 'raw'
            arrays['j_frame'] = np.array(fk)
        kpa = np.array(kp, dtype=np.float64).reshape(len(kp), -1) if kp else np.zeros((0, 51))
        sca = np.array(sc, dtype=np.float64)
        for name, v in (('kp', kpa), ('score', sca)):
            dg = _exact_decimals(v)
            j[name + '_digits'] = dg
            if dg is None:
                b, d = _enc(v)
            else:
                b, d = _enc(np.rint(v * 10.0 ** dg).astype(np.int64))
            arrays['j_' + name], meta['arrays']['j_' + name] = b, d
        meta['json'] = j
    return arrays, meta, (npz_clips, json_clips, npz, js)


def _write(path, arrays, meta):
    tmp = path + '.tmp.npz'
    arrays = dict(arrays)
    arrays['meta'] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez_compressed(tmp, **arrays)
    return tmp


def _verify(set_dir, split, files, log=print):
    """The store (already in place) must give back every npz array and JSON dict exactly."""
    npz_clips, json_clips, npz, js = files
    st = _store(set_dir)
    sp = st.splits[split]
    if sp['npz_clips'] != npz_clips or sp['json_clips'] != json_clips:
        raise AssertionError('clip lists differ')
    for c in npz_clips:
        t = st.npz_clip(split, c)
        if list(t) != list(npz[c]) or not all(np.array_equal(t[k], npz[c][k]) and t[k].dtype == npz[c][k].dtype
                                              for k in t):
            raise AssertionError('npz %s/%s differs' % (split, c))
    from utils.pose_utils import person_track
    for c in json_clips:
        if not _same_json(st.json_clip(split, c), js[c]):
            raise AssertionError('json %s/%s differs' % (split, c))
        ref = [(k, *person_track(js[c][k])) for k in sorted(js[c].keys(), key=int)]
        got = st.tracks(split, c)
        if len(ref) != len(got):
            raise AssertionError('tracks %s/%s differ' % (split, c))
        for r, g in zip(ref, got):
            if r[0] != g[0] or not all(np.array_equal(x, y) and x.dtype == y.dtype for x, y in zip(r[1:], g[1:])):
                raise AssertionError('track %s of %s/%s differs' % (r[0], split, c))


def pack(set_dir, base=None, log=print):
    """Write <set>/poses.npz from the per-clip files and verify it. Keeps the per-clip files."""
    if base is None:
        run = os.path.join(set_dir, 'run.json')
        if os.path.isfile(run):
            with open(run) as f:
                info = json.load(f)
            src = info.get('src')
            if src and 'min_score' in info and has_store(src):  # annotation/filter_set.py output
                base = src
    splits = _set_splits(set_dir)
    if not splits:
        raise ValueError('no per-clip files in %s' % set_dir)
    base_store = _store(base) if base and has_store(base) else None
    arrays, meta, files = {}, {'version': VERSION, 'splits': {}}, {}
    derived_all = base_store is not None
    for s in splits:
        a, m, f = _pack_split(os.path.join(set_dir, s), base_store, s, log)
        derived_all &= 'keep' in a
        files[s] = f
        meta['splits'][s] = m
        arrays.update({s + '|' + k: v for k, v in a.items()})
    if base_store is not None and not derived_all:   # all splits must be masks over the base, or none
        return pack(set_dir, base='', log=log) if base != '' else None
    if derived_all:
        meta['base'] = os.path.relpath(os.path.abspath(base), os.path.abspath(set_dir)).replace(os.sep, '/')
    out = _store_file(set_dir)
    tmp = _write(out, arrays, meta)
    old = out + '.old'
    if os.path.exists(out):
        os.replace(out, old)
    os.replace(tmp, out)
    try:
        _OPEN.pop(os.path.abspath(set_dir), None)
        for s in splits:
            _verify(set_dir, s, files[s], log)
    except Exception:
        st = _OPEN.pop(os.path.abspath(set_dir), None)
        if st is not None:
            st.close()
        os.remove(out)
        if os.path.exists(old):
            os.replace(old, out)
        raise
    if os.path.exists(old):
        os.remove(old)
    size = os.path.getsize(out)
    files_size = sum(os.path.getsize(os.path.join(set_dir, s, f)) for s in splits for f in os.listdir(os.path.join(set_dir, s))
                     if f.endswith('.npz') or f.endswith(SUFFIX))
    log('%s: %.1f MB (files %.1f MB)%s, json %s' % (set_dir, size / 1e6, files_size / 1e6,
                                                     ' mask over ' + meta['base'] if derived_all else '',
                                                     ','.join(sorted({m['json'].get('mode', '-') for m in meta['splits'].values()}))))
    return out


def check(set_dir, log=print):
    for s in _set_splits(set_dir):
        _verify(set_dir, s, _read_split_files(os.path.join(set_dir, s)), log)
    log('%s: store matches the files' % set_dir)


def clean(set_dir, log=print):
    """Delete the per-clip files after checking the store against them once more."""
    check(set_dir, log)
    n = 0
    for s in _set_splits(set_dir):
        d = os.path.join(set_dir, s)
        for f in os.listdir(d):
            if f.endswith('.npz') or f.endswith(SUFFIX):
                os.remove(os.path.join(d, f))
                n += 1
        if not os.listdir(d):
            os.rmdir(d)
    _OPEN.pop(os.path.abspath(set_dir), None)
    log('%s: %d per-clip files deleted' % (set_dir, n))


def unpack(set_dir, log=print):
    st = _store(set_dir)
    for s, sp in st.splits.items():
        d = os.path.join(set_dir, s)
        os.makedirs(d, exist_ok=True)
        for c in sp['npz_clips']:
            np.savez_compressed(os.path.join(d, c + '.npz'), **st.npz_clip(s, c))
        for c in sp['json_clips']:
            with open(os.path.join(d, c + SUFFIX), 'wb') as f:
                f.write(_dumps(st.json_clip(s, c)))
    log('%s: per-clip files written' % set_dir)


def prepare_write(set_dir, log=print):
    """Before a writer adds per-clip files to a set that exists only as a store: write its files back first, so the
    final pack() sees the whole set."""
    if has_store(set_dir) and not _set_splits(set_dir):
        unpack(set_dir, log)


def finish(set_dir, base=None, log=print):
    """After a writer: pack the per-clip files into <set>/poses.npz, verify, and delete the files."""
    pack(set_dir, base, log)
    clean(set_dir, log)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd', choices=['pack', 'check', 'clean', 'unpack'])
    p.add_argument('sets', nargs='+')
    p.add_argument('--base', default=None, help='pack: store the set as a mask over this set')
    a = p.parse_args()
    bad = 0
    for s in a.sets:
        try:
            if a.cmd == 'pack':
                pack(s, a.base)
            else:
                globals()[a.cmd](s)
        except Exception as e:  # keep going with the other sets
            bad += 1
            print('%s: FAILED %s: %s' % (s, type(e).__name__, e), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
