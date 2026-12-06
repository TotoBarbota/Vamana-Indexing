/* Vamana Live 3D — WebGL2 Stitched Vamana Visualizer & Engine */

export function squaredEuclideanDistance(vectors, dims, idxA, idxB) {
  const offA = idxA * dims;
  const offB = idxB * dims;
  let sum = 0.0;
  for (let d = 0; d < dims; d++) {
    const diff = vectors[offA + d] - vectors[offB + d];
    sum += diff * diff;
  }
  return sum;
}

export function createSplitMix32(seed) {
  let state = (seed >>> 0) || 1;
  return function nextRand() {
    state = (state + 0x9e3779b9) >>> 0;
    let z = Math.imul(state ^ (state >>> 16), 0x85ebca6b);
    z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35);
    return ((z ^ (z >>> 16)) >>> 0) / 4294967296;
  };
}

export function parseVam3Dataset(buffer) {
  if (!buffer || buffer.byteLength < 32) {
    throw new Error("Dataset buffer is too small.");
  }
  const bytes = new Uint8Array(buffer);
  const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (magic !== "VAM3") {
    throw new Error(`Invalid dataset magic: expected VAM3, got ${magic}`);
  }
  const dv = new DataView(buffer);
  const n = dv.getUint32(4, true);
  const dims = dv.getUint32(8, true);
  const numCategories = dv.getUint32(12, true);
  const pcaExplained = [
    dv.getFloat32(16, true),
    dv.getFloat32(20, true),
    dv.getFloat32(24, true),
  ];
  const flags = dv.getUint32(28, true);

  const catOffset = 32;
  const pcaOffset = catOffset + n * 4;
  const vecOffset = pcaOffset + n * 12;
  const expectedBytes = vecOffset + n * dims * 4;
  if (buffer.byteLength !== expectedBytes) {
    throw new Error(`Unexpected dataset size ${buffer.byteLength}, expected ${expectedBytes}`);
  }

  const categories = new Int32Array(n);
  for (let i = 0; i < n; i++) categories[i] = dv.getInt32(catOffset + i * 4, true);

  const positions = new Float32Array(n * 3);
  for (let i = 0; i < n * 3; i++) positions[i] = dv.getFloat32(pcaOffset + i * 4, true);

  const vectors = new Float32Array(n * dims);
  for (let i = 0; i < n * dims; i++) vectors[i] = dv.getFloat32(vecOffset + i * 4, true);

  const catMap = new Map();
  for (let i = 0; i < n; i++) {
    const c = categories[i];
    if (!catMap.has(c)) catMap.set(c, []);
    catMap.get(c).push(i);
  }
  const categoryEntries = Array.from(catMap.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([categoryId, points]) => ({ categoryId, points }));

  return {
    n,
    dims,
    numCategories,
    pcaExplained,
    isFvecs: (flags & 1) !== 0,
    categories,
    positions,
    vectors,
    categoryEntries,
  };
}

export function computeExactKnn5(dataset, queryId, k = 5) {
  const { n, dims, categories, positions, vectors } = dataset;
  if (queryId < 0 || queryId >= n) {
    return { exactIds: [], projectedIds: [], projectionOverlap: 0 };
  }
  const queryCat = categories[queryId];
  const exactList = [];
  const projList = [];
  const qx = positions[queryId * 3];
  const qy = positions[queryId * 3 + 1];
  const qz = positions[queryId * 3 + 2];

  const insertTop = (arr, id, dist) => {
    let at = arr.length;
    while (at > 0 && dist < arr[at - 1].dist) at--;
    if (at >= k) return;
    arr.splice(at, 0, { id, dist });
    if (arr.length > k) arr.pop();
  };

  for (let cand = 0; cand < n; cand++) {
    if (cand === queryId || categories[cand] !== queryCat) continue;
    const hd = squaredEuclideanDistance(vectors, dims, queryId, cand);
    const dx = qx - positions[cand * 3];
    const dy = qy - positions[cand * 3 + 1];
    const dz = qz - positions[cand * 3 + 2];
    insertTop(exactList, cand, hd);
    insertTop(projList, cand, dx * dx + dy * dy + dz * dz);
  }

  const exactIds = exactList.map((item) => item.id);
  const projectedIds = projList.map((item) => item.id);
  const projSet = new Set(projectedIds);
  let projectionOverlap = 0;
  for (const id of exactIds) {
    if (projSet.has(id)) projectionOverlap++;
  }
  return { exactIds, projectedIds, projectionOverlap };
}

export const CHECKPOINT_EVENTS = new Set([
  "start_point",
  "point_start",
  "search_visit",
  "prune_start",
  "prune_select",
  "candidate_pruned",
  "edge_add",
  "point_done",
  "index_done",
]);

/**
 * Generator yielding live Stitched Vamana indexing events over a parsed VAM3 dataset.
 * Mirrors src/graph.c (vamana_indexing_observed) & src/threadFunctions.c semantics.
 */
export function* stitchedVamanaSteps(dataset, { L = 100, R = 30, alpha = 1.2, seed = 42 } = {}) {
  const { dims, vectors, categoryEntries } = dataset;
  const Rsmall = Math.max(1, Math.floor(R / 2));
  const rand = createSplitMix32(seed);

  for (let catSlot = 0; catSlot < categoryEntries.length; catSlot++) {
    const { categoryId, points } = categoryEntries[catSlot];
    const m = points.length;
    const adj = Array.from({ length: m }, () => []);
    const tempMax = Math.min(Rsmall, Math.max(0, m - 1));

    for (let i = 0; i < m; i++) {
      if (tempMax <= 0) continue;
      if (tempMax >= m - 1) {
        for (let k = 0; k < m; k++) {
          if (k !== i) adj[i].push(k);
        }
      } else {
        while (adj[i].length < tempMax) {
          const edge = Math.floor(rand() * m);
          if (edge !== i && !adj[i].includes(edge)) adj[i].push(edge);
        }
      }
    }

    const initialGlobalEdges = adj.map((list, localIdx) => ({
      source: points[localIdx],
      targets: list.map((t) => points[t]),
    }));

    yield {
      type: "graph_ready",
      category: categoryId,
      catSlot,
      completedPoints: 0,
      totalPoints: m,
      initialEdges: initialGlobalEdges,
    };

    if (m <= 0) {
      yield {
        type: "index_done",
        category: categoryId,
        catSlot,
        completedPoints: 0,
        totalPoints: 0,
      };
      continue;
    }

    const medoidLocal = Math.floor(rand() * m);
    const medoidGlobal = points[medoidLocal];
    yield {
      type: "start_point",
      category: categoryId,
      catSlot,
      sourceIndex: medoidGlobal,
      completedPoints: 0,
      totalPoints: m,
    };

    if (m < Rsmall) {
      yield {
        type: "index_done",
        category: categoryId,
        catSlot,
        completedPoints: m,
        totalPoints: m,
      };
      continue;
    }

    const perm = Array.from({ length: m }, (_, i) => i);
    for (let i = m - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      const tmp = perm[i];
      perm[i] = perm[j];
      perm[j] = tmp;
    }

    function* robustPrune(pLocal, candidateLocals, completed) {
      const pGlobal = points[pLocal];
      const seen = new Set();
      const candList = [];
      for (const c of candidateLocals) {
        if (c !== pLocal && c >= 0 && c < m && !seen.has(c)) {
          seen.add(c);
          candList.push(c);
        }
      }
      for (const e of adj[pLocal]) {
        if (e !== pLocal && !seen.has(e)) {
          seen.add(e);
          candList.push(e);
        }
      }

      yield {
        type: "prune_start",
        category: categoryId,
        catSlot,
        sourceIndex: pGlobal,
        candidates: candList.map((c) => points[c]),
        completedPoints: completed,
        totalPoints: m,
      };

      adj[pLocal] = [];
      yield {
        type: "edge_clear",
        category: categoryId,
        catSlot,
        sourceIndex: pGlobal,
        completedPoints: completed,
        totalPoints: m,
      };

      const ranked = candList
        .map((localIdx, pos) => ({
          localIdx,
          dist: squaredEuclideanDistance(vectors, dims, pGlobal, points[localIdx]),
          pos,
        }))
        .sort((a, b) => (a.dist !== b.dist ? a.dist - b.dist : a.pos - b.pos));

      const active = new Uint8Array(ranked.length);
      active.fill(1);

      for (let i = 0; i < ranked.length; i++) {
        if (!active[i]) continue;
        const pStarLocal = ranked[i].localIdx;
        const pStarGlobal = points[pStarLocal];

        yield {
          type: "prune_select",
          category: categoryId,
          catSlot,
          sourceIndex: pGlobal,
          targetIndex: pStarGlobal,
          completedPoints: completed,
          totalPoints: m,
        };

        adj[pLocal].push(pStarLocal);
        yield {
          type: "edge_add",
          category: categoryId,
          catSlot,
          sourceIndex: pGlobal,
          targetIndex: pStarGlobal,
          completedPoints: completed,
          totalPoints: m,
        };

        if (adj[pLocal].length >= Rsmall) break;

        for (let j = i + 1; j < ranked.length; j++) {
          if (!active[j]) continue;
          const pPrimeLocal = ranked[j].localIdx;
          const pPrimeGlobal = points[pPrimeLocal];
          const dStarPrime = squaredEuclideanDistance(vectors, dims, pStarGlobal, pPrimeGlobal);
          if (alpha * dStarPrime <= ranked[j].dist) {
            active[j] = 0;
            yield {
              type: "candidate_pruned",
              category: categoryId,
              catSlot,
              sourceIndex: pGlobal,
              targetIndex: pPrimeGlobal,
              witnessIndex: pStarGlobal,
              completedPoints: completed,
              totalPoints: m,
            };
          }
        }
      }
    }

    for (let step = 0; step < m; step++) {
      const sLocal = perm[step];
      const sGlobal = points[sLocal];

      yield {
        type: "point_start",
        category: categoryId,
        catSlot,
        sourceIndex: sGlobal,
        completedPoints: step,
        totalPoints: m,
      };

      /* GreedySearch(medoid, sGlobal, L) */
      const V = [];
      let lamda = [medoidLocal];
      const visitedSet = new Set();
      const inLamdaSet = new Set([medoidLocal]);

      while (true) {
        let closestLocal = -1;
        let minDist = Infinity;
        let frontierSize = 0;
        for (let i = 0; i < lamda.length; i++) {
          const cand = lamda[i];
          if (visitedSet.has(cand)) continue;
          frontierSize++;
          const dist = squaredEuclideanDistance(vectors, dims, points[cand], sGlobal);
          if (dist < minDist) {
            minDist = dist;
            closestLocal = cand;
          }
        }
        if (closestLocal < 0) break;

        const pStarGlobal = points[closestLocal];
        yield {
          type: "search_visit",
          category: categoryId,
          catSlot,
          sourceIndex: sGlobal,
          targetIndex: pStarGlobal,
          frontierCount: frontierSize,
          visitedCount: V.length + 1,
          expansionNeighbors: adj[closestLocal].map((x) => points[x]),
          completedPoints: step,
          totalPoints: m,
        };

        visitedSet.add(closestLocal);
        V.push(closestLocal);

        const nbrs = adj[closestLocal];
        for (let i = 0; i < nbrs.length; i++) {
          const nb = nbrs[i];
          if (!inLamdaSet.has(nb)) {
            inLamdaSet.add(nb);
            lamda.push(nb);
          }
        }

        if (lamda.length > L) {
          lamda = lamda
            .map((localIdx, pos) => ({
              localIdx,
              dist: squaredEuclideanDistance(vectors, dims, points[localIdx], sGlobal),
              pos,
            }))
            .sort((a, b) => (a.dist !== b.dist ? a.dist - b.dist : a.pos - b.pos))
            .slice(0, L)
            .map((entry) => entry.localIdx);
          inLamdaSet.clear();
          for (const x of lamda) inLamdaSet.add(x);
        }
      }

      /* Forward RobustPrune on sLocal */
      yield* robustPrune(sLocal, V, step);

      /* Backward edge updates */
      const forwardSnapshot = adj[sLocal].slice();
      for (let j = 0; j < forwardSnapshot.length; j++) {
        const pPrimeLocal = forwardSnapshot[j];
        const pPrimeGlobal = points[pPrimeLocal];
        if (adj[pPrimeLocal].includes(sLocal)) continue;
        if (adj[pPrimeLocal].length + 1 > Rsmall) {
          yield* robustPrune(pPrimeLocal, [sLocal], step);
        } else {
          adj[pPrimeLocal].push(sLocal);
          yield {
            type: "edge_add",
            category: categoryId,
            catSlot,
            sourceIndex: pPrimeGlobal,
            targetIndex: sGlobal,
            completedPoints: step,
            totalPoints: m,
          };
        }
      }

      yield {
        type: "point_done",
        category: categoryId,
        catSlot,
        sourceIndex: sGlobal,
        expansionNeighbors: adj[sLocal].map((x) => points[x]),
        completedPoints: step + 1,
        totalPoints: m,
      };
    }

    yield {
      type: "index_done",
      category: categoryId,
      catSlot,
      completedPoints: m,
      totalPoints: m,
    };
  }
}

/* ==================== Browser 3D WebGL2 Application ==================== */

const HEAT_STOPS = [
  [32 / 255, 88 / 255, 190 / 255],
  [31 / 255, 190 / 255, 220 / 255],
  [109 / 255, 218 / 255, 122 / 255],
  [255 / 255, 205 / 255, 65 / 255],
  [235 / 255, 72 / 255, 74 / 255],
];

const CATEGORY_PALETTE = [
  [75 / 255, 164 / 255, 247 / 255],
  [247 / 255, 111 / 255, 96 / 255],
  [72 / 255, 208 / 255, 168 / 255],
  [255 / 255, 181 / 255, 73 / 255],
  [184 / 255, 133 / 255, 255 / 255],
  [61 / 255, 205 / 255, 218 / 255],
  [255 / 255, 125 / 255, 190 / 255],
  [207 / 255, 220 / 255, 104 / 255],
];

function heatColor(value) {
  const v = Math.max(0, Math.min(1, value)) * 4;
  const idx = Math.min(3, Math.floor(v));
  const t = v - idx;
  const a = HEAT_STOPS[idx];
  const b = HEAT_STOPS[idx + 1];
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

function categoryColor(cat) {
  const hash = Math.imul(cat >>> 0, 2654435761) >>> 0;
  return CATEGORY_PALETTE[hash % CATEGORY_PALETTE.length];
}

function blendRgb(from, to, t) {
  return [
    from[0] + (to[0] - from[0]) * t,
    from[1] + (to[1] - from[1]) * t,
    from[2] + (to[2] - from[2]) * t,
  ];
}

function mat4Perspective(fovyRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovyRad / 2);
  const nf = 1 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0,
  ]);
}

function normalize3(x, y, z) {
  const len = Math.hypot(x, y, z) || 1;
  return [x / len, y / len, z / len];
}

function cross3(ax, ay, az, bx, by, bz) {
  return [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx];
}

function computeCameraBasis(yaw, pitch, dist) {
  const cx = dist * Math.cos(pitch) * Math.sin(yaw);
  const cy = dist * Math.sin(pitch);
  const cz = dist * Math.cos(pitch) * Math.cos(yaw);
  const forward = normalize3(-cx, -cy, -cz);
  const right = normalize3(...cross3(forward[0], forward[1], forward[2], 0, 1, 0));
  const up = cross3(right[0], right[1], right[2], forward[0], forward[1], forward[2]);
  const view = new Float32Array([
    right[0], up[0], -forward[0], 0,
    right[1], up[1], -forward[1], 0,
    right[2], up[2], -forward[2], 0,
    -(right[0] * cx + right[1] * cy + right[2] * cz),
    -(up[0] * cx + up[1] * cy + up[2] * cz),
    forward[0] * cx + forward[1] * cy + forward[2] * cz,
    1,
  ]);
  return { camPos: [cx, cy, cz], forward, right, up, view };
}

function projectPoint(pos3, view, proj, width, height) {
  const vx = view[0] * pos3[0] + view[4] * pos3[1] + view[8] * pos3[2] + view[12];
  const vy = view[1] * pos3[0] + view[5] * pos3[1] + view[9] * pos3[2] + view[13];
  const vz = view[2] * pos3[0] + view[6] * pos3[1] + view[10] * pos3[2] + view[14];
  const vw = view[3] * pos3[0] + view[7] * pos3[1] + view[11] * pos3[2] + view[15];
  const cx = proj[0] * vx + proj[4] * vy + proj[8] * vz + proj[12] * vw;
  const cy = proj[1] * vx + proj[5] * vy + proj[9] * vz + proj[13] * vw;
  const cw = proj[3] * vx + proj[7] * vy + proj[11] * vz + proj[15] * vw;
  if (cw <= 0.001) return null;
  const nx = cx / cw;
  const ny = cy / cw;
  return {
    x: (nx * 0.5 + 0.5) * width,
    y: (0.5 - ny * 0.5) * height,
    visible: nx >= -1.05 && nx <= 1.05 && ny >= -1.05 && ny <= 1.05,
  };
}

function createProgram(gl, vsSrc, fsSrc) {
  const compile = (type, src) => {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, src);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(shader) || "Shader compile error");
    }
    return shader;
  };
  const prog = gl.createProgram();
  gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(prog) || "Program link error");
  }
  return prog;
}

function createWebGLRenderer(gl) {
  const sphereVs = `#version 300 es
    precision highp float;
    layout(location = 0) in vec2 aCorner;
    layout(location = 1) in vec3 aPos;
    layout(location = 2) in float aRadius;
    layout(location = 3) in vec4 aColor;
    uniform mat4 uView;
    uniform mat4 uProj;
    out vec3 vViewPos;
    out vec3 vViewCenter;
    out float vRadius;
    out vec4 vColor;
    void main() {
      vec4 viewCenter = uView * vec4(aPos, 1.0);
      vec3 quadPos = viewCenter.xyz + vec3(aCorner * (aRadius * 1.35), aRadius);
      vViewPos = quadPos;
      vViewCenter = viewCenter.xyz;
      vRadius = aRadius;
      vColor = aColor;
      gl_Position = uProj * vec4(quadPos, 1.0);
    }`;

  const sphereFs = `#version 300 es
    precision highp float;
    uniform mat4 uProj;
    in vec3 vViewPos;
    in vec3 vViewCenter;
    in float vRadius;
    in vec4 vColor;
    out vec4 fragColor;
    void main() {
      vec3 D = normalize(vViewPos);
      vec3 oc = -vViewCenter;
      float b = dot(oc, D);
      float c = dot(oc, oc) - vRadius * vRadius;
      float disc = b * b - c;
      if (disc < 0.0) discard;
      float t = -b - sqrt(disc);
      if (t <= 0.0) discard;
      vec3 hitView = D * t;
      vec3 normal = normalize(hitView - vViewCenter);
      vec3 lightDir = normalize(vec3(0.45, 0.72, 0.53));
      float diff = max(dot(normal, lightDir), 0.0);
      vec3 halfDir = normalize(lightDir - D);
      float spec = pow(max(dot(normal, halfDir), 0.0), 28.0);
      float rim = pow(1.0 - max(dot(normal, -D), 0.0), 2.5);
      vec3 lit = vColor.rgb * (0.42 + 0.58 * diff) + vec3(0.22) * spec + vColor.rgb * (0.14 * rim);
      fragColor = vec4(lit, vColor.a);
      vec4 clip = uProj * vec4(hitView, 1.0);
      float ndcDepth = clip.z / clip.w;
      gl_FragDepth = 0.5 * (gl_DepthRange.diff * ndcDepth + gl_DepthRange.near + gl_DepthRange.far);
    }`;

  const ringVs = `#version 300 es
    precision highp float;
    layout(location = 0) in vec2 aCorner;
    layout(location = 1) in vec3 aPos;
    layout(location = 2) in float aRadius;
    layout(location = 3) in vec4 aColor;
    uniform mat4 uView;
    uniform mat4 uProj;
    out vec2 vUv;
    out vec4 vColor;
    void main() {
      vec4 viewCenter = uView * vec4(aPos, 1.0);
      vec3 quadPos = viewCenter.xyz + vec3(aCorner * aRadius, 0.02);
      vUv = aCorner;
      vColor = aColor;
      gl_Position = uProj * vec4(quadPos, 1.0);
    }`;

  const ringFs = `#version 300 es
    precision highp float;
    in vec2 vUv;
    in vec4 vColor;
    out vec4 fragColor;
    void main() {
      float d = length(vUv);
      float ring = smoothstep(0.66, 0.76, d) * (1.0 - smoothstep(0.89, 1.0, d));
      float alpha = ring * vColor.a;
      if (alpha < 0.02) discard;
      fragColor = vec4(vColor.rgb, alpha);
    }`;

  const lineVs = `#version 300 es
    precision highp float;
    layout(location = 0) in vec3 aPos;
    layout(location = 1) in vec4 aColor;
    uniform mat4 uView;
    uniform mat4 uProj;
    out vec4 vColor;
    void main() {
      vColor = aColor;
      gl_Position = uProj * uView * vec4(aPos, 1.0);
    }`;

  const lineFs = `#version 300 es
    precision highp float;
    uniform float uAlphaScale;
    in vec4 vColor;
    out vec4 fragColor;
    void main() {
      fragColor = vec4(vColor.rgb, vColor.a * uAlphaScale);
    }`;

  const sphereProg = createProgram(gl, sphereVs, sphereFs);
  const ringProg = createProgram(gl, ringVs, ringFs);
  const lineProg = createProgram(gl, lineVs, lineFs);

  const quadVerts = new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]);
  const quadBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
  gl.bufferData(gl.ARRAY_BUFFER, quadVerts, gl.STATIC_DRAW);

  const makeInstanceVao = (buf) => {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 32, 12);
    gl.vertexAttribDivisor(2, 1);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 4, gl.FLOAT, false, 32, 16);
    gl.vertexAttribDivisor(3, 1);
    gl.bindVertexArray(null);
    return vao;
  };

  const sphereBuf = gl.createBuffer();
  const sphereVao = makeInstanceVao(sphereBuf);
  const ringBuf = gl.createBuffer();
  const ringVao = makeInstanceVao(ringBuf);

  const makeLineVao = (buf) => {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
    gl.bindVertexArray(null);
    return vao;
  };

  const gridBuf = gl.createBuffer();
  const gridVao = makeLineVao(gridBuf);
  const baseEdgesBuf = gl.createBuffer();
  const baseEdgesVao = makeLineVao(baseEdgesBuf);
  const overlayBuf = gl.createBuffer();
  const overlayVao = makeLineVao(overlayBuf);

  /* Static 20x20 ground grid + PC1/2/3 axes */
  const gridData = [];
  const pushSeg = (ax, ay, az, bx, by, bz, r, g, b, a) => {
    gridData.push(ax, ay, az, r, g, b, a, bx, by, bz, r, g, b, a);
  };
  for (let i = -10; i <= 10; i++) {
    const major = i === 0;
    const c = major ? 0.34 : 0.19;
    const a = major ? 0.5 : 0.3;
    pushSeg(-10, 0, i, 10, 0, i, c, c + 0.05, c + 0.11, a);
    pushSeg(i, 0, -10, i, 0, 10, c, c + 0.05, c + 0.11, a);
  }
  pushSeg(-19, 0, 0, 19, 0, 0, 218 / 255, 100 / 255, 104 / 255, 0.65);
  pushSeg(0, -19, 0, 0, 19, 0, 105 / 255, 202 / 255, 143 / 255, 0.65);
  pushSeg(0, 0, -19, 0, 0, 19, 100 / 255, 163 / 255, 231 / 255, 0.65);
  const gridVertCount = gridData.length / 7;
  gl.bindBuffer(gl.ARRAY_BUFFER, gridBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(gridData), gl.STATIC_DRAW);

  let baseEdgeVertCount = 0;

  return {
    uploadBaseEdges(lineFloats) {
      baseEdgeVertCount = lineFloats.length / 7;
      gl.bindBuffer(gl.ARRAY_BUFFER, baseEdgesBuf);
      gl.bufferData(gl.ARRAY_BUFFER, lineFloats, gl.DYNAMIC_DRAW);
    },
    render({ view, proj, sphereFloats, sphereCount, ringFloats, ringCount, overlayFloats, focusActive }) {
      gl.clearColor(10 / 255, 15 / 255, 24 / 255, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);

      /* 1. Opaque ray-casted 3D spheres write exact depth */
      gl.depthMask(true);
      gl.disable(gl.BLEND);
      if (sphereCount > 0) {
        gl.useProgram(sphereProg);
        gl.uniformMatrix4fv(gl.getUniformLocation(sphereProg, "uView"), false, view);
        gl.uniformMatrix4fv(gl.getUniformLocation(sphereProg, "uProj"), false, proj);
        gl.bindBuffer(gl.ARRAY_BUFFER, sphereBuf);
        gl.bufferData(gl.ARRAY_BUFFER, sphereFloats.subarray(0, sphereCount * 8), gl.DYNAMIC_DRAW);
        gl.bindVertexArray(sphereVao);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, sphereCount);
      }

      /* 2. Blended grid, base graph edges, overlay rays, and focus rings */
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);

      gl.useProgram(lineProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, "uView"), false, view);
      gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, "uProj"), false, proj);
      const uAlphaLoc = gl.getUniformLocation(lineProg, "uAlphaScale");

      gl.uniform1f(uAlphaLoc, 1.0);
      gl.bindVertexArray(gridVao);
      gl.drawArrays(gl.LINES, 0, gridVertCount);

      if (baseEdgeVertCount > 0) {
        gl.uniform1f(uAlphaLoc, focusActive ? 0.25 : 1.0);
        gl.bindVertexArray(baseEdgesVao);
        gl.drawArrays(gl.LINES, 0, baseEdgeVertCount);
      }

      const overlayVertCount = overlayFloats.length / 7;
      if (overlayVertCount > 0) {
        gl.uniform1f(uAlphaLoc, 1.0);
        gl.bindBuffer(gl.ARRAY_BUFFER, overlayBuf);
        gl.bufferData(gl.ARRAY_BUFFER, overlayFloats, gl.DYNAMIC_DRAW);
        gl.bindVertexArray(overlayVao);
        gl.drawArrays(gl.LINES, 0, overlayVertCount);
      }

      if (ringCount > 0) {
        gl.useProgram(ringProg);
        gl.uniformMatrix4fv(gl.getUniformLocation(ringProg, "uView"), false, view);
        gl.uniformMatrix4fv(gl.getUniformLocation(ringProg, "uProj"), false, proj);
        gl.bindBuffer(gl.ARRAY_BUFFER, ringBuf);
        gl.bufferData(gl.ARRAY_BUFFER, ringFloats.subarray(0, ringCount * 8), gl.DYNAMIC_DRAW);
        gl.bindVertexArray(ringVao);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, ringCount);
      }

      gl.depthMask(true);
      gl.bindVertexArray(null);
    },
  };
}

function initBrowserApp() {
  const glCanvas = document.getElementById("glCanvas");
  const labelCanvas = document.getElementById("labelCanvas");
  const fallbackEl = document.getElementById("webglFallback");
  const gl = glCanvas.getContext("webgl2", { antialias: true, alpha: false });
  if (!gl) {
    fallbackEl.hidden = false;
    return;
  }
  const labelCtx = labelCanvas.getContext("2d");
  const renderer = createWebGLRenderer(gl);

  const ui = {
    hudProjection: document.getElementById("hudProjection"),
    hudVariance: document.getElementById("hudVariance"),
    hudFps: document.getElementById("hudFps"),
    paramSummary: document.getElementById("paramSummary"),
    datasetSelect: document.getElementById("datasetSelect"),
    btnParams: document.getElementById("btnParams"),
    paramsDrawer: document.getElementById("paramsDrawer"),
    inputL: document.getElementById("inputL"),
    inputR: document.getElementById("inputR"),
    inputAlpha: document.getElementById("inputAlpha"),
    inputSeed: document.getElementById("inputSeed"),
    btnRestart: document.getElementById("btnRestart"),
    btnPause: document.getElementById("btnPause"),
    btnSlower: document.getElementById("btnSlower"),
    btnFaster: document.getElementById("btnFaster"),
    btnMaxSpeed: document.getElementById("btnMaxSpeed"),
    btnStep: document.getElementById("btnStep"),
    btnKnn: document.getElementById("btnKnn"),
    btnColorMode: document.getElementById("btnColorMode"),
    btnFocus: document.getElementById("btnFocus"),
    btnFollow: document.getElementById("btnFollow"),
    delayLabel: document.getElementById("delayLabel"),
    statePill: document.getElementById("statePill"),
    stateLabel: document.getElementById("stateLabel"),
    categoryProgress: document.getElementById("categoryProgress"),
    liveMessage: document.getElementById("liveMessage"),
    liveSub: document.getElementById("liveSub"),
    progressFill: document.getElementById("progressFill"),
    selectedId: document.getElementById("selectedId"),
    selectedMeta: document.getElementById("selectedMeta"),
    knnSummary: document.getElementById("knnSummary"),
    knnChips: document.getElementById("knnChips"),
    linksHeader: document.getElementById("linksHeader"),
    linksList: document.getElementById("linksList"),
    colorLegendTitle: document.getElementById("colorLegendTitle"),
    heatBar: document.getElementById("heatBar"),
    heatLabels: document.getElementById("heatLabels"),
    heatMaxLabel: document.getElementById("heatMaxLabel"),
    graphTotals: document.getElementById("graphTotals"),
  };

  const state = {
    dataset: null,
    generator: null,
    L: 100,
    R: 30,
    Rsmall: 15,
    alpha: 1.2,
    seed: 42,
    paused: false,
    delayMs: 35,
    followCurrent: true,
    focusEnabled: true,
    knnEnabled: true,
    categoryColorMode: false,
    indexingFinished: false,
    eventsSeen: 0,
    graphRevision: 0,
    cachedGraphRevision: -1,
    outgoing: [],
    startPoints: new Map(),
    activeCategory: -1,
    completedPoints: 0,
    totalPoints: 0,
    selectedPoint: 0,
    hoveredPoint: -1,
    currentPoint: -1,
    highlightSource: -1,
    highlightTarget: -1,
    highlightWitness: -1,
    lastEvent: "",
    focusMode: "none",
    searchExpandedPoint: -1,
    searchNeighbors: [],
    searchVisits: [],
    pruneSource: -1,
    pruneCandidates: new Set(),
    liveMessage: "Loading dataset…",
    knnCache: new Map(),
    yaw: 0.85,
    pitch: 0.38,
    cameraDistance: 34.0,
    lastStepTs: 0,
    fpsFrames: 0,
    fpsTimer: performance.now(),
    fpsText: "— FPS",
    uiDirty: true,
    sphereFloats: new Float32Array(1),
    ringFloats: new Float32Array(256 * 8),
  };

  function getEdgeDirectionCount() {
    let sum = 0;
    for (let i = 0; i < state.outgoing.length; i++) sum += state.outgoing[i].length;
    return sum;
  }

  function rebuildBaseEdges() {
    if (!state.dataset) return;
    const pos = state.dataset.positions;
    const total = getEdgeDirectionCount();
    const floats = new Float32Array(total * 14);
    let ptr = 0;
    const r = 92 / 255, g = 137 / 255, b = 177 / 255, a = 58 / 255;
    for (let from = 0; from < state.outgoing.length; from++) {
      const list = state.outgoing[from];
      const fx = pos[from * 3], fy = pos[from * 3 + 1], fz = pos[from * 3 + 2];
      for (let e = 0; e < list.length; e++) {
        const to = list[e];
        floats[ptr++] = fx; floats[ptr++] = fy; floats[ptr++] = fz;
        floats[ptr++] = r; floats[ptr++] = g; floats[ptr++] = b; floats[ptr++] = a;
        floats[ptr++] = pos[to * 3]; floats[ptr++] = pos[to * 3 + 1]; floats[ptr++] = pos[to * 3 + 2];
        floats[ptr++] = r; floats[ptr++] = g; floats[ptr++] = b; floats[ptr++] = a;
      }
    }
    renderer.uploadBaseEdges(floats);
    state.cachedGraphRevision = state.graphRevision;
  }

  function applyEvent(ev) {
    state.eventsSeen++;
    state.lastEvent = ev.type;
    state.activeCategory = ev.category;
    state.completedPoints = ev.completedPoints;
    state.totalPoints = ev.totalPoints;

    switch (ev.type) {
      case "graph_ready":
        for (const item of ev.initialEdges) {
          state.outgoing[item.source] = item.targets.slice();
        }
        state.graphRevision++;
        state.focusMode = "none";
        state.liveMessage = `Initial random graph for category ${ev.category}`;
        break;
      case "start_point":
        state.startPoints.set(ev.category, ev.sourceIndex);
        state.liveMessage = `Greedy search start · point #${ev.sourceIndex}`;
        break;
      case "point_start":
        state.currentPoint = ev.sourceIndex;
        if (state.followCurrent) state.selectedPoint = ev.sourceIndex;
        state.searchVisits = [];
        state.searchExpandedPoint = -1;
        state.searchNeighbors = [];
        state.focusMode = "search";
        state.highlightSource = ev.sourceIndex;
        state.highlightTarget = -1;
        state.highlightWitness = -1;
        state.liveMessage = `Search #${ev.sourceIndex} from #${state.startPoints.get(ev.category) ?? "—"}`;
        break;
      case "search_visit":
        state.highlightSource = ev.sourceIndex;
        state.highlightTarget = ev.targetIndex;
        state.searchExpandedPoint = ev.targetIndex;
        state.searchNeighbors = ev.expansionNeighbors;
        state.searchVisits.push(ev.targetIndex);
        if (state.searchVisits.length > 64) state.searchVisits.shift();
        state.liveMessage = `Search target #${ev.sourceIndex} · expand #${ev.targetIndex} · visited ${ev.visitedCount} · frontier ${ev.frontierCount}`;
        break;
      case "prune_start":
        if (state.followCurrent) state.selectedPoint = ev.sourceIndex;
        state.highlightSource = ev.sourceIndex;
        state.highlightTarget = -1;
        state.highlightWitness = -1;
        state.focusMode = "prune";
        state.pruneSource = ev.sourceIndex;
        state.pruneCandidates = new Set(ev.candidates);
        state.liveMessage = `Prune #${ev.sourceIndex} · ${ev.candidates.length} candidates · max ${state.Rsmall} links`;
        break;
      case "edge_clear":
        state.outgoing[ev.sourceIndex] = [];
        state.graphRevision++;
        break;
      case "prune_select":
        state.highlightSource = ev.sourceIndex;
        state.highlightTarget = ev.targetIndex;
        state.liveMessage = `Prune #${ev.sourceIndex}: pick #${ev.targetIndex} · α ${state.alpha.toFixed(2)}`;
        break;
      case "candidate_pruned":
        state.highlightSource = ev.sourceIndex;
        state.highlightTarget = ev.targetIndex;
        state.highlightWitness = ev.witnessIndex;
        state.pruneCandidates.delete(ev.targetIndex);
        state.liveMessage = `Reject #${ev.targetIndex} · α-covered by witness #${ev.witnessIndex}`;
        break;
      case "edge_add": {
        const list = state.outgoing[ev.sourceIndex];
        if (!list.includes(ev.targetIndex)) list.push(ev.targetIndex);
        state.graphRevision++;
        state.highlightSource = ev.sourceIndex;
        state.highlightTarget = ev.targetIndex;
        if (state.focusMode === "prune" && ev.sourceIndex === state.pruneSource) {
          state.pruneCandidates.delete(ev.targetIndex);
        }
        state.liveMessage = `Kept edge #${ev.sourceIndex} → #${ev.targetIndex}`;
        break;
      }
      case "point_done":
        state.highlightSource = ev.sourceIndex;
        state.highlightTarget = -1;
        state.focusMode = "search";
        state.searchExpandedPoint = ev.sourceIndex;
        state.searchNeighbors = ev.expansionNeighbors;
        state.liveMessage = `Point #${ev.sourceIndex} complete · ${ev.completedPoints} / ${ev.totalPoints} in category`;
        break;
      case "index_done":
        state.focusMode = "none";
        state.searchExpandedPoint = -1;
        state.searchNeighbors = [];
        state.pruneSource = -1;
        state.pruneCandidates.clear();
        state.liveMessage = `Category ${ev.category} finished`;
        break;
    }
    state.uiDirty = true;
  }

  function stepGeneratorOneCheckpoint() {
    if (!state.generator || state.indexingFinished) return false;
    while (true) {
      const next = state.generator.next();
      if (next.done) {
        state.indexingFinished = true;
        state.focusMode = "none";
        state.liveMessage = `Indexing complete · all ${state.dataset.numCategories} categories`;
        state.uiDirty = true;
        return false;
      }
      applyEvent(next.value);
      if (CHECKPOINT_EVENTS.has(next.value.type)) return true;
    }
  }

  function resetIndexing({ keepPaused = false } = {}) {
    if (!state.dataset) return;
    state.L = Math.max(4, Math.min(200, parseInt(ui.inputL.value, 10) || 100));
    state.R = Math.max(4, Math.min(60, parseInt(ui.inputR.value, 10) || 30));
    if (state.R % 2 !== 0) state.R = Math.max(4, state.R - 1);
    state.Rsmall = Math.max(1, Math.floor(state.R / 2));
    state.alpha = Math.max(1.0, Math.min(2.5, parseFloat(ui.inputAlpha.value) || 1.2));
    state.seed = Math.max(1, parseInt(ui.inputSeed.value, 10) || 42);

    ui.inputL.value = String(state.L);
    ui.inputR.value = String(state.R);
    ui.inputAlpha.value = state.alpha.toFixed(1);
    ui.inputSeed.value = String(state.seed);
    ui.paramSummary.textContent = `L ${state.L} · α ${state.alpha.toFixed(2)} · R ${state.R} (${state.Rsmall}/cat)`;
    ui.heatMaxLabel.textContent = `${state.Rsmall} links`;

    state.outgoing = Array.from({ length: state.dataset.n }, () => []);
    state.startPoints.clear();
    state.indexingFinished = false;
    state.paused = keepPaused;
    state.eventsSeen = 0;
    state.graphRevision++;
    state.cachedGraphRevision = -1;
    state.selectedPoint = 0;
    state.currentPoint = -1;
    state.highlightSource = -1;
    state.highlightTarget = -1;
    state.highlightWitness = -1;
    state.focusMode = "none";
    state.searchExpandedPoint = -1;
    state.searchNeighbors = [];
    state.searchVisits = [];
    state.pruneSource = -1;
    state.pruneCandidates.clear();
    state.liveMessage = "Preparing stitched Vamana indexing";
    state.generator = stitchedVamanaSteps(state.dataset, {
      L: state.L,
      R: state.R,
      alpha: state.alpha,
      seed: state.seed,
    });
    state.lastStepTs = performance.now();
    state.uiDirty = true;
  }

  async function loadDataset(url) {
    state.paused = true;
    state.liveMessage = "Loading dataset…";
    state.uiDirty = true;
    updateInspectorDOM();
    try {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const buffer = await resp.arrayBuffer();
      const ds = parseVam3Dataset(buffer);
      state.dataset = ds;
      state.knnCache.clear();
      state.sphereFloats = new Float32Array(ds.n * 8);
      ui.hudProjection.textContent = `PCA ${ds.dims}D → 3D`;
      ui.hudVariance.textContent = `PC1 ${ds.pcaExplained[0].toFixed(1)}% · PC2 ${ds.pcaExplained[1].toFixed(1)}% · PC3 ${ds.pcaExplained[2].toFixed(1)}% · ${ds.n}-point slice`;
      resetIndexing({ keepPaused: false });
    } catch (err) {
      ui.statePill.dataset.state = "error";
      ui.stateLabel.textContent = "Load error";
      ui.liveMessage.textContent = `Could not load ${url}: ${err.message}`;
    }
  }

  function getKnnInfo(pointId) {
    if (!state.dataset || pointId < 0 || pointId >= state.dataset.n) return null;
    if (!state.knnCache.has(pointId)) {
      state.knnCache.set(pointId, computeExactKnn5(state.dataset, pointId, 5));
    }
    return state.knnCache.get(pointId);
  }

  function selectNode(id) {
    if (!state.dataset || id < 0 || id >= state.dataset.n) return;
    state.selectedPoint = id;
    state.followCurrent = false;
    state.uiDirty = true;
  }

  function updateInspectorDOM() {
    if (!state.uiDirty) return;
    state.uiDirty = false;

    const status = state.indexingFinished ? "complete" : state.paused ? "paused" : "running";
    ui.statePill.dataset.state = status;
    ui.stateLabel.textContent = status === "complete" ? "Complete" : status === "paused" ? "Paused" : "Running";
    ui.btnPause.textContent = state.paused ? "Resume" : "Pause";
    ui.btnPause.classList.toggle("active", state.paused);
    ui.btnMaxSpeed.classList.toggle("active", state.delayMs === 0);
    ui.btnKnn.classList.toggle("active", state.knnEnabled);
    ui.btnColorMode.classList.toggle("active", state.categoryColorMode);
    ui.btnFocus.classList.toggle("active", state.focusEnabled);
    ui.btnFollow.classList.toggle("active", state.followCurrent);
    ui.delayLabel.textContent = state.delayMs === 0 ? "Step delay: 0 ms (max)" : `Step delay: ${state.delayMs} ms`;

    const catText = state.activeCategory === -1 ? "All (-1)" : String(state.activeCategory);
    ui.categoryProgress.textContent = `Category ${catText} · ${state.completedPoints} / ${state.totalPoints}`;
    const pct = state.totalPoints > 0 ? Math.min(100, (100 * state.completedPoints) / state.totalPoints) : 0;
    ui.progressFill.style.width = `${pct.toFixed(1)}%`;

    ui.liveMessage.textContent = state.liveMessage;
    const startId = state.startPoints.get(state.activeCategory);
    ui.liveSub.textContent = `Start #${startId ?? "—"} · step focus ${state.focusEnabled ? "ON" : "OFF"} · ${state.followCurrent ? "following" : "manual"}`;

    if (!state.dataset) return;
    const sel = state.selectedPoint;
    const links = state.outgoing[sel] || [];
    const cat = state.dataset.categories[sel];
    ui.selectedId.textContent = `#${sel}`;
    ui.selectedMeta.textContent = `category ${cat === -1 ? "none (-1)" : cat} · degree ${links.length} / ${state.Rsmall}`;

    const knn = getKnnInfo(sel);
    if (knn && knn.exactIds.length > 0) {
      const linkSet = new Set(links);
      let overlap = 0;
      for (const id of knn.exactIds) if (linkSet.has(id)) overlap++;
      ui.knnSummary.textContent = `Exact 5-NN (${state.dataset.dims}D): graph ${overlap}/${knn.exactIds.length} · PCA3D ${knn.projectionOverlap}/${knn.exactIds.length}`;
      ui.knnChips.innerHTML = knn.exactIds
        .map((id) => `<button type="button" class="knn-chip ${linkSet.has(id) ? "in-graph" : ""}" data-node="${id}">#${id}</button>`)
        .join("");
    } else {
      ui.knnSummary.textContent = "Exact 5-NN: only 1 point in category";
      ui.knnChips.innerHTML = "";
    }

    ui.linksHeader.textContent = `Outgoing links (${links.length})`;
    ui.linksList.innerHTML = links
      .map((target) => {
        const tCat = state.dataset.categories[target];
        return `<button type="button" class="link-item" data-node="${target}"><span>#${target}</span><span class="link-item-cat">${tCat === -1 ? "graph" : `cat ${tCat}`}</span></button>`;
      })
      .join("");

    ui.colorLegendTitle.textContent = state.categoryColorMode ? "Category palette" : "Degree heat";
    ui.heatBar.classList.toggle("category-mode", state.categoryColorMode);
    ui.heatLabels.style.visibility = state.categoryColorMode ? "hidden" : "visible";
    ui.graphTotals.textContent = `${state.dataset.n} nodes · ${getEdgeDirectionCount()} edges · ${state.eventsSeen} events`;
  }

  function pickNodeAt(clientX, clientY) {
    if (!state.dataset) return -1;
    const rect = glCanvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    if (x < 0 || y < 0 || x > rect.width || y > rect.height) return -1;

    const aspect = rect.width / Math.max(1, rect.height);
    const { camPos, forward, right, up } = computeCameraBasis(state.yaw, state.pitch, state.cameraDistance);
    const tanHalf = Math.tan((45 * Math.PI) / 360);
    const ndcX = (2 * x) / rect.width - 1;
    const ndcY = 1 - (2 * y) / rect.height;
    const dir = normalize3(
      forward[0] + right[0] * (ndcX * tanHalf * aspect) + up[0] * (ndcY * tanHalf),
      forward[1] + right[1] * (ndcX * tanHalf * aspect) + up[1] * (ndcY * tanHalf),
      forward[2] + right[2] * (ndcX * tanHalf * aspect) + up[2] * (ndcY * tanHalf)
    );

    const pickRadius = 0.25;
    let bestId = -1;
    let bestT = Infinity;
    const pos = state.dataset.positions;
    for (let i = 0; i < state.dataset.n; i++) {
      const ocx = camPos[0] - pos[i * 3];
      const ocy = camPos[1] - pos[i * 3 + 1];
      const ocz = camPos[2] - pos[i * 3 + 2];
      const b = ocx * dir[0] + ocy * dir[1] + ocz * dir[2];
      const c = ocx * ocx + ocy * ocy + ocz * ocz - pickRadius * pickRadius;
      const disc = b * b - c;
      if (disc < 0) continue;
      const t = -b - Math.sqrt(disc);
      if (t > 0 && t < bestT) {
        bestT = t;
        bestId = i;
      }
    }
    return bestId;
  }

  /* Pointer & Touch Orbit/Zoom/Click */
  let pointerState = { dragging: false, moved: false, startX: 0, startY: 0, lastX: 0, lastY: 0 };
  const activeTouches = new Map();
  let lastPinchDist = 0;

  glCanvas.addEventListener("pointerdown", (e) => {
    glCanvas.setPointerCapture(e.pointerId);
    activeTouches.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (activeTouches.size === 1) {
      pointerState = { dragging: true, moved: false, startX: e.clientX, startY: e.clientY, lastX: e.clientX, lastY: e.clientY };
      glCanvas.classList.add("dragging");
    } else if (activeTouches.size === 2) {
      pointerState.dragging = false;
      const pts = Array.from(activeTouches.values());
      lastPinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
    }
  });

  glCanvas.addEventListener("pointermove", (e) => {
    if (activeTouches.has(e.pointerId)) {
      activeTouches.set(e.pointerId, { x: e.clientX, y: e.clientY });
    }
    if (activeTouches.size === 2) {
      const pts = Array.from(activeTouches.values());
      const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      if (lastPinchDist > 0) {
        state.cameraDistance = Math.max(8, Math.min(95, state.cameraDistance * (lastPinchDist / dist)));
      }
      lastPinchDist = dist;
      return;
    }
    if (pointerState.dragging) {
      const dx = e.clientX - pointerState.lastX;
      const dy = e.clientY - pointerState.lastY;
      if (Math.hypot(e.clientX - pointerState.startX, e.clientY - pointerState.startY) > 4) {
        pointerState.moved = true;
      }
      state.yaw -= dx * 0.007;
      state.pitch = Math.max(-1.45, Math.min(1.45, state.pitch + dy * 0.007));
      pointerState.lastX = e.clientX;
      pointerState.lastY = e.clientY;
    } else {
      const hit = pickNodeAt(e.clientX, e.clientY);
      state.hoveredPoint = hit;
      glCanvas.classList.toggle("hovering", hit >= 0);
    }
  });

  const endPointer = (e) => {
    activeTouches.delete(e.pointerId);
    if (activeTouches.size < 2) lastPinchDist = 0;
    if (pointerState.dragging) {
      glCanvas.classList.remove("dragging");
      if (!pointerState.moved) {
        const hit = pickNodeAt(e.clientX, e.clientY);
        if (hit >= 0) selectNode(hit);
      }
      pointerState.dragging = false;
    }
  };
  glCanvas.addEventListener("pointerup", endPointer);
  glCanvas.addEventListener("pointercancel", endPointer);
  glCanvas.addEventListener("contextmenu", (e) => e.preventDefault());
  glCanvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    state.cameraDistance = Math.max(8, Math.min(95, state.cameraDistance * Math.exp(e.deltaY * 0.0011)));
  }, { passive: false });

  /* Inspector & Keyboard Bindings */
  ui.datasetSelect.addEventListener("change", () => loadDataset(ui.datasetSelect.value));
  ui.btnParams.addEventListener("click", () => {
    const isHidden = ui.paramsDrawer.hidden;
    ui.paramsDrawer.hidden = !isHidden;
    ui.btnParams.setAttribute("aria-expanded", String(isHidden));
  });
  ui.btnRestart.addEventListener("click", () => resetIndexing({ keepPaused: false }));
  ui.btnPause.addEventListener("click", () => { state.paused = !state.paused; state.uiDirty = true; });
  ui.btnStep.addEventListener("click", () => { state.paused = true; stepGeneratorOneCheckpoint(); });
  ui.btnSlower.addEventListener("click", () => {
    state.delayMs = state.delayMs === 0 ? 15 : Math.min(1000, state.delayMs * 2);
    state.uiDirty = true;
  });
  ui.btnFaster.addEventListener("click", () => {
    state.delayMs = state.delayMs <= 12 ? 0 : Math.floor(state.delayMs / 2);
    state.uiDirty = true;
  });
  ui.btnMaxSpeed.addEventListener("click", () => { state.delayMs = 0; state.paused = false; state.uiDirty = true; });
  ui.btnKnn.addEventListener("click", () => { state.knnEnabled = !state.knnEnabled; state.uiDirty = true; });
  ui.btnColorMode.addEventListener("click", () => { state.categoryColorMode = !state.categoryColorMode; state.uiDirty = true; });
  ui.btnFocus.addEventListener("click", () => { state.focusEnabled = !state.focusEnabled; state.uiDirty = true; });
  ui.btnFollow.addEventListener("click", () => { state.followCurrent = !state.followCurrent; state.uiDirty = true; });

  const handleNodeClick = (e) => {
    const btn = e.target.closest("[data-node]");
    if (!btn) return;
    selectNode(parseInt(btn.dataset.node, 10));
  };
  ui.linksList.addEventListener("click", handleNodeClick);
  ui.knnChips.addEventListener("click", handleNodeClick);

  window.addEventListener("keydown", (e) => {
    if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;
    if (e.code === "Space") { e.preventDefault(); ui.btnPause.click(); }
    else if (e.key === "n" || e.key === "N") ui.btnStep.click();
    else if (e.key === "+" || e.key === "=") ui.btnFaster.click();
    else if (e.key === "-" || e.key === "_") ui.btnSlower.click();
    else if (e.key === "m" || e.key === "M") ui.btnMaxSpeed.click();
    else if (e.key === "f" || e.key === "F") ui.btnFollow.click();
    else if (e.key === "k" || e.key === "K") ui.btnKnn.click();
    else if (e.key === "c" || e.key === "C") ui.btnColorMode.click();
    else if (e.key === "h" || e.key === "H") ui.btnFocus.click();
    else if (e.key === "ArrowRight" && state.dataset) selectNode((state.selectedPoint + 1) % state.dataset.n);
    else if (e.key === "ArrowLeft" && state.dataset) selectNode((state.selectedPoint - 1 + state.dataset.n) % state.dataset.n);
  });

  function pushOverlayLine(arr, pos, from, to, r, g, b, a) {
    arr.push(
      pos[from * 3], pos[from * 3 + 1], pos[from * 3 + 2], r, g, b, a,
      pos[to * 3], pos[to * 3 + 1], pos[to * 3 + 2], r, g, b, a
    );
  }

  function pushRing(buf, count, pos, id, radius, r, g, b, a) {
    const off = count * 8;
    buf[off] = pos[id * 3];
    buf[off + 1] = pos[id * 3 + 1];
    buf[off + 2] = pos[id * 3 + 2];
    buf[off + 3] = radius;
    buf[off + 4] = r;
    buf[off + 5] = g;
    buf[off + 6] = b;
    buf[off + 7] = a;
    return count + 1;
  }

  function renderFrame(now) {
    /* Advance Vamana simulation */
    if (state.dataset && !state.paused && !state.indexingFinished) {
      if (state.delayMs === 0) {
        const budgetEnd = performance.now() + 12.0;
        let count = 0;
        while (count < 450 && performance.now() < budgetEnd) {
          if (!stepGeneratorOneCheckpoint()) break;
          count++;
        }
      } else if (now - state.lastStepTs >= state.delayMs) {
        stepGeneratorOneCheckpoint();
        state.lastStepTs = now;
      }
    }

    if (state.graphRevision !== state.cachedGraphRevision) rebuildBaseEdges();
    updateInspectorDOM();

    /* Resize canvas cleanly with devicePixelRatio */
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = glCanvas.clientWidth;
    const cssH = glCanvas.clientHeight;
    const targetW = Math.max(1, Math.round(cssW * dpr));
    const targetH = Math.max(1, Math.round(cssH * dpr));
    if (glCanvas.width !== targetW || glCanvas.height !== targetH) {
      glCanvas.width = targetW;
      glCanvas.height = targetH;
      labelCanvas.width = targetW;
      labelCanvas.height = targetH;
    }
    gl.viewport(0, 0, glCanvas.width, glCanvas.height);

    const aspect = cssW / Math.max(1, cssH);
    const proj = mat4Perspective((45 * Math.PI) / 180, aspect, 0.2, 250.0);
    const { view } = computeCameraBasis(state.yaw, state.pitch, state.cameraDistance);

    const focusActive = state.focusEnabled && state.focusMode !== "none";
    const startId = state.startPoints.get(state.activeCategory) ?? -1;

    let sphereCount = 0;
    let ringCount = 0;
    const overlayLines = [];

    if (state.dataset) {
      const ds = state.dataset;
      const pos = ds.positions;
      const sf = state.sphereFloats;
      const rf = state.ringFloats;
      const baseRadius = 0.14;
      const roleMap = new Map();

      if (focusActive) {
        if (state.focusMode === "search") {
          for (const v of state.searchVisits) roleMap.set(v, "visited");
          roleMap.set(state.searchExpandedPoint, "active");
          for (const nb of state.searchNeighbors) roleMap.set(nb, "frontier");
        } else if (state.focusMode === "prune") {
          roleMap.set(state.pruneSource, "active");
          for (const c of state.pruneCandidates) roleMap.set(c, "prune_cand");
          if (state.lastEvent === "candidate_pruned") {
            roleMap.set(state.highlightTarget, "rejected");
            roleMap.set(state.highlightWitness, "witness");
          }
        }
        if (startId >= 0) roleMap.set(startId, "start");
        if (state.currentPoint >= 0) roleMap.set(state.currentPoint, "query");
      }

      const dimTarget = [17 / 255, 24 / 255, 35 / 255];
      for (let i = 0; i < ds.n; i++) {
        let rgb = state.categoryColorMode
          ? categoryColor(ds.categories[i])
          : heatColor(state.outgoing[i].length / Math.max(1, state.Rsmall));
        let rad = baseRadius;
        const role = roleMap.get(i);

        if (focusActive && !role) {
          rgb = blendRgb(rgb, dimTarget, 0.84);
          rad *= 0.58;
        } else if (role === "frontier") {
          rgb = blendRgb(rgb, [66 / 255, 205 / 255, 229 / 255], 0.58);
          ringCount = pushRing(rf, ringCount, pos, i, rad * 1.9, 67 / 255, 216 / 255, 231 / 255, 0.9);
        } else if (role === "visited") {
          rgb = blendRgb(rgb, [1, 151 / 255, 74 / 255], 0.55);
        } else if (role === "start") {
          rgb = blendRgb(rgb, [1, 194 / 255, 87 / 255], 0.62);
        } else if (role === "prune_cand") {
          rgb = blendRgb(rgb, [177 / 255, 115 / 255, 232 / 255], 0.62);
          ringCount = pushRing(rf, ringCount, pos, i, rad * 1.9, 177 / 255, 115 / 255, 232 / 255, 0.9);
        } else if (role === "rejected") {
          rgb = [244 / 255, 82 / 255, 81 / 255];
          ringCount = pushRing(rf, ringCount, pos, i, rad * 2.05, 244 / 255, 82 / 255, 81 / 255, 1.0);
        } else if (role === "witness") {
          rgb = [190 / 255, 112 / 255, 1];
          ringCount = pushRing(rf, ringCount, pos, i, rad * 2.05, 190 / 255, 112 / 255, 1, 1.0);
        } else if (role === "active" || role === "query") {
          rgb = blendRgb(rgb, [1, 225 / 255, 113 / 255], 0.72);
          rad *= 1.25;
        }

        const off = sphereCount * 8;
        sf[off] = pos[i * 3];
        sf[off + 1] = pos[i * 3 + 1];
        sf[off + 2] = pos[i * 3 + 2];
        sf[off + 3] = rad;
        sf[off + 4] = rgb[0];
        sf[off + 5] = rgb[1];
        sf[off + 6] = rgb[2];
        sf[off + 7] = 1.0;
        sphereCount++;
      }

      /* Trail, selected, hovered, and START rings */
      if (state.focusEnabled && state.focusMode !== "prune") {
        const trailStart = Math.max(0, state.searchVisits.length - 12);
        for (let i = trailStart; i < state.searchVisits.length && ringCount < 250; i++) {
          const id = state.searchVisits[i];
          const alpha = (95 + (150 * (i - trailStart + 1)) / (state.searchVisits.length - trailStart)) / 255;
          ringCount = pushRing(rf, ringCount, pos, id, baseRadius * 2.15, 1, 157 / 255, 73 / 255, alpha);
        }
      }
      if (state.selectedPoint >= 0 && ringCount < 252) {
        ringCount = pushRing(rf, ringCount, pos, state.selectedPoint, baseRadius * 2.4, 247 / 255, 248 / 255, 1, 1.0);
      }
      if (state.hoveredPoint >= 0 && state.hoveredPoint !== state.selectedPoint && ringCount < 253) {
        ringCount = pushRing(rf, ringCount, pos, state.hoveredPoint, baseRadius * 2.2, 67 / 255, 216 / 255, 231 / 255, 0.85);
      }
      if (state.focusEnabled && startId >= 0 && ringCount < 254) {
        ringCount = pushRing(rf, ringCount, pos, startId, baseRadius * 2.9, 1, 194 / 255, 87 / 255, 0.95);
      }

      /* Overlay rays */
      if (!focusActive && state.selectedPoint >= 0) {
        for (const nb of state.outgoing[state.selectedPoint]) {
          pushOverlayLine(overlayLines, pos, state.selectedPoint, nb, 61 / 255, 194 / 255, 196 / 255, 0.72);
        }
      }
      if (!focusActive && state.knnEnabled && state.selectedPoint >= 0) {
        const knn = getKnnInfo(state.selectedPoint);
        if (knn) {
          for (const nb of knn.exactIds) {
            pushOverlayLine(overlayLines, pos, state.selectedPoint, nb, 1, 197 / 255, 91 / 255, 0.94);
          }
        }
      }
      if (focusActive && state.focusMode === "search" && state.searchExpandedPoint >= 0) {
        for (const nb of state.searchNeighbors) {
          pushOverlayLine(overlayLines, pos, state.searchExpandedPoint, nb, 67 / 255, 216 / 255, 231 / 255, 0.92);
        }
      }
      if (focusActive && state.focusMode === "prune" && state.pruneSource >= 0) {
        for (const c of state.pruneCandidates) {
          pushOverlayLine(overlayLines, pos, state.pruneSource, c, 177 / 255, 115 / 255, 232 / 255, 0.62);
        }
      }
      if (state.focusEnabled && state.highlightSource >= 0 && state.highlightTarget >= 0 &&
          state.lastEvent !== "search_visit") {
        const isReject = state.lastEvent === "candidate_pruned";
        pushOverlayLine(
          overlayLines, pos, state.highlightSource, state.highlightTarget,
          isReject ? 244 / 255 : 1, isReject ? 82 / 255 : 210 / 255, isReject ? 81 / 255 : 74 / 255, 1.0
        );
      }
      if (state.focusEnabled && state.lastEvent === "candidate_pruned" &&
          state.highlightWitness >= 0 && state.highlightTarget >= 0) {
        pushOverlayLine(overlayLines, pos, state.highlightWitness, state.highlightTarget, 190 / 255, 112 / 255, 1, 0.9);
      }
    }

    renderer.render({
      view,
      proj,
      sphereFloats: state.sphereFloats,
      sphereCount,
      ringFloats: state.ringFloats,
      ringCount,
      overlayFloats: new Float32Array(overlayLines),
      focusActive,
    });

    /* 2D Overlay Labels (PC1/2/3, START, hovered) */
    labelCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    labelCtx.clearRect(0, 0, cssW, cssH);
    labelCtx.font = '600 11px "Space Grotesk", system-ui, sans-serif';
    const axes = [
      { pos: [19.4, 0, 0], text: "PC1", color: "#ee8586" },
      { pos: [0, 19.4, 0], text: "PC2", color: "#85e0a7" },
      { pos: [0, 0, 19.4], text: "PC3", color: "#87b9f6" },
    ];
    for (const ax of axes) {
      const p = projectPoint(ax.pos, view, proj, cssW, cssH);
      if (p && p.visible) {
        labelCtx.fillStyle = ax.color;
        labelCtx.fillText(ax.text, p.x + 4, p.y - 4);
      }
    }
    if (state.dataset && state.focusEnabled && startId >= 0) {
      const sp = [
        state.dataset.positions[startId * 3],
        state.dataset.positions[startId * 3 + 1],
        state.dataset.positions[startId * 3 + 2],
      ];
      const p = projectPoint(sp, view, proj, cssW, cssH);
      if (p && p.visible) {
        labelCtx.fillStyle = "#ffd382";
        labelCtx.fillText("START", p.x + 8, p.y - 8);
      }
    }
    if (state.dataset && state.hoveredPoint >= 0) {
      const hp = [
        state.dataset.positions[state.hoveredPoint * 3],
        state.dataset.positions[state.hoveredPoint * 3 + 1],
        state.dataset.positions[state.hoveredPoint * 3 + 2],
      ];
      const p = projectPoint(hp, view, proj, cssW, cssH);
      if (p && p.visible) {
        labelCtx.fillStyle = "#e8eff7";
        labelCtx.fillText(`#${state.hoveredPoint}`, p.x + 8, p.y + 4);
      }
    }

    state.fpsFrames++;
    if (now - state.fpsTimer >= 500) {
      const fps = Math.round((state.fpsFrames * 1000) / (now - state.fpsTimer));
      ui.hudFps.textContent = `${fps} FPS`;
      state.fpsFrames = 0;
      state.fpsTimer = now;
    }

    requestAnimationFrame(renderFrame);
  }

  loadDataset(ui.datasetSelect.value);
  requestAnimationFrame(renderFrame);
}

if (typeof document !== "undefined") {
  initBrowserApp();
}
