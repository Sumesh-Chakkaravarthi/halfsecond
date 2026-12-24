/**
 * HalfSecond Studio — Procedural PBR Canvas Texture & Normal-Map Synthesizer
 * Generates crisp offline GPU textures (brushed metal, telemetry circuit etch,
 * packet-loss warning chevrons, radial acoustic diffuser bump maps) so WebGL2
 * surfaces look richly manufactured with zero downloaded image assets.
 */

function uploadCanvasTexture(gl, canvas, repeat = true) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, canvas);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  const wrap = repeat ? gl.REPEAT : gl.CLAMP_TO_EDGE;
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrap);
  gl.generateMipmap(gl.TEXTURE_2D);
  return tex;
}

export function createBrushedMetalTexture(gl, size = 256, tint = '#1c3b48') {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = tint;
  ctx.fillRect(0, 0, size, size);

  for (let y = 0; y < size; y++) {
    const shade = 0.85 + Math.sin(y * 0.37) * 0.06 + (Math.random() - 0.5) * 0.14;
    const alpha = Math.max(0.02, Math.min(0.28, (shade - 0.78) * 0.8));
    ctx.fillStyle = shade > 0.92 ? `rgba(210,245,240,${alpha})` : `rgba(3,12,18,${alpha})`;
    ctx.fillRect(0, y, size, 1);
  }

  // Subtle horizontal hairline scratches
  for (let i = 0; i < 60; i++) {
    const y = Math.random() * size;
    const x = Math.random() * size;
    const len = 18 + Math.random() * 90;
    ctx.fillStyle = `rgba(142,244,207,${(0.02 + Math.random() * 0.04).toFixed(3)})`;
    ctx.fillRect(x, y, len, 1);
  }

  return uploadCanvasTexture(gl, canvas, true);
}

export function createTelemetryGridTexture(gl, size = 512, lineCol = 'rgba(142,244,207,0.22)') {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#071923';
  ctx.fillRect(0, 0, size, size);

  // Fine sub-grid
  ctx.strokeStyle = 'rgba(56,189,248,0.08)';
  ctx.lineWidth = 1;
  const sub = size / 16;
  for (let i = 0; i <= 16; i++) {
    const p = i * sub;
    ctx.beginPath(); ctx.moveTo(p, 0); ctx.lineTo(p, size); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, p); ctx.lineTo(size, p); ctx.stroke();
  }

  // Major calibrated grid
  ctx.strokeStyle = lineCol;
  ctx.lineWidth = 1.5;
  const maj = size / 4;
  for (let i = 0; i <= 4; i++) {
    const p = i * maj;
    ctx.beginPath(); ctx.moveTo(p, 0); ctx.lineTo(p, size); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, p); ctx.lineTo(size, p); ctx.stroke();
  }

  // Corner registration crosshairs
  ctx.strokeStyle = 'rgba(142,244,207,0.55)';
  ctx.lineWidth = 2;
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      const cx = c * maj;
      const cy = r * maj;
      ctx.beginPath(); ctx.moveTo(cx - 8, cy); ctx.lineTo(cx + 8, cy); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(cx, cy - 8); ctx.lineTo(cx, cy + 8); ctx.stroke();
    }
  }
  return uploadCanvasTexture(gl, canvas, true);
}

export function createHazardChevronTexture(gl, size = 256) {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#241505';
  ctx.fillRect(0, 0, size, size);

  ctx.strokeStyle = '#f59e0b';
  ctx.lineWidth = 22;
  for (let i = -size; i < size * 2; i += 52) {
    ctx.beginPath();
    ctx.moveTo(i, 0);
    ctx.lineTo(i + size, size);
    ctx.stroke();
  }
  return uploadCanvasTexture(gl, canvas, true);
}

export function createAcousticDiffuserTexture(gl, size = 256) {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const half = size * 0.5;
  const grad = ctx.createRadialGradient(half, half, 4, half, half, half);
  grad.addColorStop(0, 'rgba(142,244,207,0.55)');
  grad.addColorStop(0.5, 'rgba(56,189,248,0.18)');
  grad.addColorStop(1, 'rgba(6,17,24,0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  ctx.strokeStyle = 'rgba(142,244,207,0.28)';
  ctx.lineWidth = 1.5;
  for (let r = 18; r < half; r += 20) {
    ctx.beginPath();
    ctx.arc(half, half, r, 0, Math.PI * 2);
    ctx.stroke();
  }
  return uploadCanvasTexture(gl, canvas, false);
}

export function createStatusRingTexture(gl, label, sublabel, accentHex = '#8ef4cf', size = 256) {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const cx = size * 0.5, cy = size * 0.5, r = size * 0.43;

  ctx.clearRect(0, 0, size, size);
  ctx.fillStyle = 'rgba(5, 16, 24, 0.85)';
  ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.fill();

  ctx.strokeStyle = accentHex;
  ctx.lineWidth = 4;
  ctx.setLineDash([12, 8]);
  ctx.beginPath(); ctx.arc(cx, cy, r - 6, 0, Math.PI * 2); ctx.stroke();
  ctx.setLineDash([]);

  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#f2f5f3';
  ctx.font = '700 40px ui-monospace, SFMono-Regular, monospace';
  ctx.fillText(label, cx, cy - 10);
  ctx.fillStyle = accentHex;
  ctx.font = '600 18px ui-monospace, SFMono-Regular, monospace';
  ctx.fillText(sublabel, cx, cy + 28);

  return uploadCanvasTexture(gl, canvas, false);
}
