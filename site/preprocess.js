// The same steps as src/boneage/preprocess.py: gray, pad to a square, resize to 512. Never stretches.

export function toGray(rgba) {
  const gray = new Uint8Array(rgba.length / 4);
  let coloured = 0;
  for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
    const r = rgba[p], g = rgba[p + 1], b = rgba[p + 2];
    gray[i] = (r * 4899 + g * 9617 + b * 1868 + 8192) >> 14; // OpenCV's gray formula
    if (Math.max(r, g, b) - Math.min(r, g, b) > 40) coloured++;
  }
  return { gray, coloured: coloured / gray.length };
}

function median(counts, total) { // matches int(np.median(...)) for whole-number pixels
  const at = k => { let seen = 0; for (let v = 0; v < 256; v++) if ((seen += counts[v]) > k) return v; };
  return Math.floor((at(Math.floor((total - 1) / 2)) + at(Math.floor(total / 2))) / 2);
}

const roundEven = x => { const r = Math.round(x); return Math.abs(x % 1) === 0.5 && r % 2 ? r - 1 : r; };

export function padValue(gray, width, height) {
  const edge = new Uint32Array(256), typical = new Uint32Array(256);
  let edgeCount = 0, typicalCount = 0;
  const portrait = height >= width;
  const n = Math.max(1, roundEven((portrait ? width : height) * 0.02));
  const add = (x, y) => { edge[gray[y * width + x]]++; edgeCount++; };
  if (portrait) for (let y = 0; y < height; y++) for (let k = 0; k < n; k++) { add(k, y); add(width - 1 - k, y); }
  else for (let k = 0; k < n; k++) for (let x = 0; x < width; x++) { add(x, k); add(x, height - 1 - k); }
  for (let y = 0; y < height; y += 4) for (let x = 0; x < width; x += 4) { typical[gray[y * width + x]]++; typicalCount++; }
  return Math.min(median(edge, edgeCount), median(typical, typicalCount));
}

// For every output pixel: which input pixels it uses, and how much of each.
function weights(from, to) {
  const scale = from / to, list = [];
  for (let i = 0; i < to; i++) {
    const row = [];
    if (scale >= 1) { // shrink: average the area, like cv2.INTER_AREA
      const a = i * scale, b = Math.min(from, a + scale);
      for (let k = Math.floor(a); k < Math.ceil(b - 1e-9); k++) row.push([k, (Math.min(b, k + 1) - Math.max(a, k)) / (b - a)]);
    } else { // enlarge: blend the two nearest, like cv2.INTER_LINEAR
      const c = (i + 0.5) * scale - 0.5, k = Math.floor(c), f = c - k;
      row.push([Math.max(0, k), 1 - f], [Math.min(from - 1, k + 1), f]);
    }
    list.push(row);
  }
  return list;
}

export function preprocess(gray, width, height, size = 512) {
  const pad = padValue(gray, width, height), side = Math.max(width, height);
  const top = (side - height) >> 1, left = (side - width) >> 1;
  const w = weights(side, size), out = new Float32Array(size * size);
  const lines = new Map(); // input rows already resized sideways
  const line = y => {
    if (lines.has(y)) return lines.get(y);
    const made = new Float64Array(size), row = y - top;
    for (let i = 0; i < size; i++) {
      let sum = 0;
      for (const [k, part] of w[i]) {
        const x = k - left;
        sum += part * (row >= 0 && row < height && x >= 0 && x < width ? gray[row * width + x] : pad);
      }
      made[i] = sum;
    }
    lines.set(y, made);
    return made;
  };
  for (let j = 0; j < size; j++) {
    for (const y of lines.keys()) if (y < w[j][0][0]) lines.delete(y);
    for (const [y, part] of w[j]) { const l = line(y); for (let i = 0; i < size; i++) out[j * size + i] += part * l[i]; }
    for (let i = 0; i < size; i++) out[j * size + i] = Math.min(255, Math.max(0, roundEven(out[j * size + i])));
  }
  return { pixels: out, pad };
}
