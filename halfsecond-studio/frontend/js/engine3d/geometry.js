/**
 * HalfSecond Studio — Procedural 3D Geometry Builders
 * All generators return indexed Float32Arrays: { positions, normals, uvs, indices }.
 */

import { bezierCubicPoint, bezierCubicTangent, Vec3 } from './math.js';

export function createBox(w = 1, h = 1, d = 1) {
  const hw = w * 0.5, hh = h * 0.5, hd = d * 0.5;
  const faces = [
    // +Z
    { n: [0, 0, 1], v: [[-hw, -hh, hd], [hw, -hh, hd], [hw, hh, hd], [-hw, hh, hd]] },
    // -Z
    { n: [0, 0, -1], v: [[hw, -hh, -hd], [-hw, -hh, -hd], [-hw, hh, -hd], [hw, hh, -hd]] },
    // +X
    { n: [1, 0, 0], v: [[hw, -hh, hd], [hw, -hh, -hd], [hw, hh, -hd], [hw, hh, hd]] },
    // -X
    { n: [-1, 0, 0], v: [[-hw, -hh, -hd], [-hw, -hh, hd], [-hw, hh, hd], [-hw, hh, -hd]] },
    // +Y
    { n: [0, 1, 0], v: [[-hw, hh, hd], [hw, hh, hd], [hw, hh, -hd], [-hw, hh, -hd]] },
    // -Y
    { n: [0, -1, 0], v: [[-hw, -hh, -hd], [hw, -hh, -hd], [hw, -hh, hd], [-hw, -hh, hd]] },
  ];
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];
  faces.forEach((f, fi) => {
    const base = fi * 4;
    const fuv = [[0, 0], [1, 0], [1, 1], [0, 1]];
    f.v.forEach((p, vi) => {
      positions.push(p[0], p[1], p[2]);
      normals.push(f.n[0], f.n[1], f.n[2]);
      uvs.push(fuv[vi][0], fuv[vi][1]);
    });
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
  });
  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    indices: new Uint16Array(indices),
  };
}

/** Smoothly chamfered/beveled monolith for hero digit cards & architectural slabs. */
export function createBeveledSlab(w = 1.4, h = 1.9, d = 0.28, bevel = 0.08) {
  const segsX = 3, segsY = 3;
  const geom = createBox(w, h, d);
  // Subtle edge taper on outer vertices gives refined specular rim catch-lights
  const pos = geom.positions;
  const norm = geom.normals;
  for (let i = 0; i < pos.length; i += 3) {
    const nx = norm[i], ny = norm[i + 1], nz = norm[i + 2];
    if (Math.abs(nz) > 0.5) {
      pos[i] *= (w - bevel) / w;
      pos[i + 1] *= (h - bevel) / h;
    }
    if (Math.abs(nx) > 0.5 || Math.abs(ny) > 0.5) {
      const s = 1.0 - (segsX + segsY) * 0.002;
      pos[i + 2] *= s;
    }
  }
  return geom;
}

export function createPlane(w = 10, h = 10, segX = 1, segY = 1) {
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];
  for (let iy = 0; iy <= segY; iy++) {
    const v = iy / segY;
    for (let ix = 0; ix <= segX; ix++) {
      const u = ix / segX;
      positions.push((u - 0.5) * w, (v - 0.5) * h, 0);
      normals.push(0, 0, 1);
      uvs.push(u, v);
    }
  }
  const stride = segX + 1;
  for (let iy = 0; iy < segY; iy++) {
    for (let ix = 0; ix < segX; ix++) {
      const a = iy * stride + ix;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      indices.push(a, b, d, a, d, c);
    }
  }
  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    indices: new Uint16Array(indices),
  };
}

/** Ribbon aligned along X axis for GPU vertex-displaced 3D audio waveforms. */
export function createWaveformRibbon(length = 14, height = 1.4, segsX = 140) {
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];
  for (let i = 0; i <= segsX; i++) {
    const u = i / segsX;
    const x = (u - 0.5) * length;
    // Bottom & top vertex pair
    positions.push(x, -height * 0.5, 0, x, height * 0.5, 0);
    normals.push(0, 0, 1, 0, 0, 1);
    uvs.push(u, 0, u, 1);
    if (i < segsX) {
      const base = i * 2;
      indices.push(base, base + 2, base + 3, base, base + 3, base + 1);
    }
  }
  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    indices: new Uint16Array(indices),
  };
}

export function createSphere(radius = 1, widthSegs = 24, heightSegs = 16) {
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];
  for (let iy = 0; iy <= heightSegs; iy++) {
    const v = iy / heightSegs;
    const phi = v * Math.PI;
    for (let ix = 0; ix <= widthSegs; ix++) {
      const u = ix / widthSegs;
      const theta = u * Math.PI * 2;
      const nx = -Math.cos(theta) * Math.sin(phi);
      const ny = Math.cos(phi);
      const nz = Math.sin(theta) * Math.sin(phi);
      positions.push(nx * radius, ny * radius, nz * radius);
      normals.push(nx, ny, nz);
      uvs.push(u, 1 - v);
    }
  }
  const stride = widthSegs + 1;
  for (let iy = 0; iy < heightSegs; iy++) {
    for (let ix = 0; ix < widthSegs; ix++) {
      const a = iy * stride + ix;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      if (iy !== 0) indices.push(a, d, b);
      if (iy !== heightSegs - 1) indices.push(a, c, d);
    }
  }
  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    indices: new Uint16Array(indices),
  };
}

export function createTorus(radius = 2, tube = 0.08, radialSegs = 16, tubularSegs = 64, arc = Math.PI * 2) {
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];
  for (let j = 0; j <= radialSegs; j++) {
    const v = (j / radialSegs) * Math.PI * 2;
    const cosV = Math.cos(v);
    const sinV = Math.sin(v);
    for (let i = 0; i <= tubularSegs; i++) {
      const u = (i / tubularSegs) * arc;
      const cosU = Math.cos(u);
      const sinU = Math.sin(u);
      const px = (radius + tube * cosV) * cosU;
      const py = (radius + tube * cosV) * sinU;
      const pz = tube * sinV;
      positions.push(px, py, pz);
      const cx = radius * cosU;
      const cy = radius * sinU;
      const nx = px - cx, ny = py - cy, nz = pz;
      const len = Math.hypot(nx, ny, nz) || 1;
      normals.push(nx / len, ny / len, nz / len);
      uvs.push(i / tubularSegs, j / radialSegs);
    }
  }
  const stride = tubularSegs + 1;
  for (let j = 0; j < radialSegs; j++) {
    for (let i = 0; i < tubularSegs; i++) {
      const a = j * stride + i;
      const b = (j + 1) * stride + i;
      const c = (j + 1) * stride + i + 1;
      const d = j * stride + i + 1;
      indices.push(a, b, d, b, c, d);
    }
  }
  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    indices: new Uint16Array(indices),
  };
}

export function createCylinder(topR = 0.5, botR = 0.5, height = 1, segs = 24) {
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];
  const hh = height * 0.5;
  const slope = (botR - topR) / height;

  for (let i = 0; i <= segs; i++) {
    const u = i / segs;
    const theta = u * Math.PI * 2;
    const c = Math.cos(theta), s = Math.sin(theta);
    const nx = c, ny = slope, nz = s;
    const nl = Math.hypot(nx, ny, nz) || 1;
    // Top
    positions.push(c * topR, hh, s * topR);
    normals.push(nx / nl, ny / nl, nz / nl);
    uvs.push(u, 1);
    // Bottom
    positions.push(c * botR, -hh, s * botR);
    normals.push(nx / nl, ny / nl, nz / nl);
    uvs.push(u, 0);
    if (i < segs) {
      const b = i * 2;
      indices.push(b, b + 1, b + 3, b, b + 3, b + 2);
    }
  }
  // Top cap
  const topCenter = positions.length / 3;
  positions.push(0, hh, 0); normals.push(0, 1, 0); uvs.push(0.5, 0.5);
  for (let i = 0; i <= segs; i++) {
    const theta = (i / segs) * Math.PI * 2;
    positions.push(Math.cos(theta) * topR, hh, Math.sin(theta) * topR);
    normals.push(0, 1, 0);
    uvs.push(0.5 + 0.5 * Math.cos(theta), 0.5 + 0.5 * Math.sin(theta));
    if (i < segs) indices.push(topCenter, topCenter + 1 + i + 1, topCenter + 1 + i);
  }
  // Bottom cap
  const botCenter = positions.length / 3;
  positions.push(0, -hh, 0); normals.push(0, -1, 0); uvs.push(0.5, 0.5);
  for (let i = 0; i <= segs; i++) {
    const theta = (i / segs) * Math.PI * 2;
    positions.push(Math.cos(theta) * botR, -hh, Math.sin(theta) * botR);
    normals.push(0, -1, 0);
    uvs.push(0.5 + 0.5 * Math.cos(theta), 0.5 + 0.5 * Math.sin(theta));
    if (i < segs) indices.push(botCenter, botCenter + 1 + i, botCenter + 1 + i + 1);
  }
  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    indices: new Uint16Array(indices),
  };
}

/** 3D curved cubic Bezier tube for Transformer attention arcs & network beams. */
export function createBezierTube(p0, p1, p2, p3, radius = 0.032, tubularSegs = 36, radialSegs = 8) {
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];
  const up = Vec3.create(0, 1, 0);
  const altUp = Vec3.create(0, 0, 1);

  for (let i = 0; i <= tubularSegs; i++) {
    const t = i / tubularSegs;
    const pt = bezierCubicPoint(p0, p1, p2, p3, t);
    const tang = bezierCubicTangent(p0, p1, p2, p3, t);
    const refUp = Math.abs(Vec3.dot(tang, up)) > 0.92 ? altUp : up;
    const right = Vec3.normalize(Vec3.create(), Vec3.cross(Vec3.create(), tang, refUp));
    const binorm = Vec3.normalize(Vec3.create(), Vec3.cross(Vec3.create(), right, tang));

    for (let j = 0; j <= radialSegs; j++) {
      const a = (j / radialSegs) * Math.PI * 2;
      const ca = Math.cos(a), sa = Math.sin(a);
      const nx = right[0] * ca + binorm[0] * sa;
      const ny = right[1] * ca + binorm[1] * sa;
      const nz = right[2] * ca + binorm[2] * sa;
      positions.push(pt[0] + nx * radius, pt[1] + ny * radius, pt[2] + nz * radius);
      normals.push(nx, ny, nz);
      uvs.push(t, j / radialSegs);
    }
  }
  const stride = radialSegs + 1;
  for (let i = 0; i < tubularSegs; i++) {
    for (let j = 0; j < radialSegs; j++) {
      const a = i * stride + j;
      const b = a + stride;
      const c = b + 1;
      const d = a + 1;
      indices.push(a, b, d, b, c, d);
    }
  }
  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    indices: new Uint16Array(indices),
  };
}

/** Floor holographic radar grid lines (returned as vertex + color Float32Arrays). */
export function createRadarGridLines(size = 28, divisions = 28, mainColor = [0.1, 0.36, 0.40], axisColor = [0.32, 0.85, 0.72]) {
  const positions = [];
  const colors = [];
  const half = size * 0.5;
  const step = size / divisions;
  for (let i = 0; i <= divisions; i++) {
    const p = -half + i * step;
    const isCenter = i === Math.floor(divisions / 2);
    const col = isCenter ? axisColor : mainColor;
    // Along Z
    positions.push(p, 0, -half, p, 0, half);
    colors.push(...col, ...col);
    // Along X
    positions.push(-half, 0, p, half, 0, p);
    colors.push(...col, ...col);
  }
  return {
    positions: new Float32Array(positions),
    colors: new Float32Array(colors),
    vertexCount: positions.length / 3,
  };
}

/** Polar radar ring + radial spoke wireframe. */
export function createPolarRings(radii = [3, 6, 9, 12], segs = 96, color = [0.14, 0.52, 0.50]) {
  const positions = [];
  const colors = [];
  radii.forEach((r, ri) => {
    const fade = 1.0 - ri * 0.18;
    for (let i = 0; i < segs; i++) {
      const a0 = (i / segs) * Math.PI * 2;
      const a1 = ((i + 1) / segs) * Math.PI * 2;
      positions.push(Math.cos(a0) * r, 0, Math.sin(a0) * r, Math.cos(a1) * r, 0, Math.sin(a1) * r);
      colors.push(color[0] * fade, color[1] * fade, color[2] * fade, color[0] * fade, color[1] * fade, color[2] * fade);
    }
  });
  return {
    positions: new Float32Array(positions),
    colors: new Float32Array(colors),
    vertexCount: positions.length / 3,
  };
}

/** Wireframe bounding bracket box (for 500 ms holographic lens edges). */
export function createWireBox(w = 1, h = 1, d = 1, color = [0.56, 0.96, 0.81]) {
  const hw = w * 0.5, hh = h * 0.5, hd = d * 0.5;
  const pts = [
    [-hw, -hh, -hd], [hw, -hh, -hd], [hw, -hh, -hd], [hw, hh, -hd],
    [hw, hh, -hd], [-hw, hh, -hd], [-hw, hh, -hd], [-hw, -hh, -hd],
    [-hw, -hh, hd], [hw, -hh, hd], [hw, -hh, hd], [hw, hh, hd],
    [hw, hh, hd], [-hw, hh, hd], [-hw, hh, hd], [-hw, -hh, hd],
    [-hw, -hh, -hd], [-hw, -hh, hd], [hw, -hh, -hd], [hw, -hh, hd],
    [hw, hh, -hd], [hw, hh, hd], [-hw, hh, -hd], [-hw, hh, hd],
  ];
  const positions = new Float32Array(pts.flat());
  const colors = new Float32Array(pts.length * 3);
  for (let i = 0; i < pts.length; i++) {
    colors[i * 3] = color[0];
    colors[i * 3 + 1] = color[1];
    colors[i * 3 + 2] = color[2];
  }
  return { positions, colors, vertexCount: pts.length };
}

/** Line list connecting arbitrary 3D pairs [{a, b, color}]. */
export function createLineSegments(segments) {
  const positions = new Float32Array(segments.length * 6);
  const colors = new Float32Array(segments.length * 6);
  segments.forEach((seg, i) => {
    const o = i * 6;
    positions[o] = seg.a[0]; positions[o + 1] = seg.a[1]; positions[o + 2] = seg.a[2];
    positions[o + 3] = seg.b[0]; positions[o + 4] = seg.b[1]; positions[o + 5] = seg.b[2];
    const c = seg.color || [0.56, 0.96, 0.81];
    colors[o] = c[0]; colors[o + 1] = c[1]; colors[o + 2] = c[2];
    colors[o + 3] = c[0]; colors[o + 4] = c[1]; colors[o + 5] = c[2];
  });
  return { positions, colors, vertexCount: segments.length * 2 };
}

/** Billboard quad centered at origin (corners in [-0.5..0.5]). */
export function createBillboardQuad() {
  const positions = new Float32Array([
    -0.5, -0.5, 0.5, -0.5, 0.5, 0.5,
    -0.5, -0.5, 0.5, 0.5, -0.5, 0.5,
  ]);
  const uvs = new Float32Array([
    0, 0, 1, 0, 1, 1,
    0, 0, 1, 1, 0, 1,
  ]);
  return { positions, uvs, vertexCount: 6 };
}

/** Unit 3D rounded octahedron / crystal core for Transformer query tokens. */
export function createOctaCrystal(radius = 0.65, height = 1.1) {
  const hh = height * 0.5;
  const r = radius;
  const tris = [
    [[0, hh, 0], [r, 0, 0], [0, 0, r]],
    [[0, hh, 0], [0, 0, r], [-r, 0, 0]],
    [[0, hh, 0], [-r, 0, 0], [0, 0, -r]],
    [[0, hh, 0], [0, 0, -r], [r, 0, 0]],
    [[0, -hh, 0], [0, 0, r], [r, 0, 0]],
    [[0, -hh, 0], [-r, 0, 0], [0, 0, r]],
    [[0, -hh, 0], [0, 0, -r], [-r, 0, 0]],
    [[0, -hh, 0], [r, 0, 0], [0, 0, -r]],
  ];
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];
  tris.forEach((tri, ti) => {
    const a = tri[0], b = tri[1], c = tri[2];
    const e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    const n = Vec3.normalize(Vec3.create(), Vec3.cross(Vec3.create(), e1, e2));
    [a, b, c].forEach((p, vi) => {
      positions.push(p[0], p[1], p[2]);
      normals.push(n[0], n[1], n[2]);
      uvs.push(vi === 0 ? 0.5 : vi === 1 ? 0 : 1, vi === 0 ? 1 : 0);
    });
    indices.push(ti * 3, ti * 3 + 1, ti * 3 + 2);
  });
  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    indices: new Uint16Array(indices),
  };
}
