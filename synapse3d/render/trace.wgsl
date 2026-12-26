// Path tracer: follows light backward from the camera through reflections, glass and soft shadows.

struct Params {
  camera: mat4x4<f32>,
  size: vec4<u32>,          // width, height, sample number, max bounces
  lens: vec4<f32>,          // tan(fov/2), aperture radius, focus distance, environment strength
  top: vec4<f32>,           // background, linear; w: light count
  bottom: vec4<f32>,        // w: emissive triangle count
  ambient: vec4<f32>,       // w: total emissive area
  window: vec4<u32>,        // first row, row count, seed, instance count
  fog: vec4<f32>,           // density, 1 / height, forward glow, farthest distance
  mist: vec4<f32>,          // fog colour; w: 1 when the camera sees the surroundings instead of the backdrop
  sun: vec4<f32>,           // direction to the sun; w: cosine of its radius, 2 for none
  sun_color: vec4<f32>,     // brightness of the disc
  more: vec4<u32>,          // where the fog picture starts in ``image``
};
struct Node { lo: vec3<f32>, first: u32, hi: vec3<f32>, count: u32 };
struct Tri { p0: vec4<f32>, p1: vec4<f32>, p2: vec4<f32>, n0: vec4<f32>, n1: vec4<f32>, n2: vec4<f32>, tint: vec3<u32>, pad: u32 };
// color.w alpha; surface: metallic, roughness, ior, texture; layers: coat, sheen, subsurface, bump height
// scatter: distance light travels inside, wetness; extra: strands, coat roughness, tile size
struct Mat { color: vec4<f32>, emissive: vec4<f32>, surface: vec4<f32>, layers: vec4<f32>, scatter: vec4<f32>, extra: vec4<f32> };
struct Inst { a0: vec4<f32>, a1: vec4<f32>, a2: vec4<f32>, b0: vec4<f32>, b1: vec4<f32>, b2: vec4<f32>, info: vec4<u32> };  // world to local, local to world; root node, material
struct Light { position: vec4<f32>, direction: vec4<f32>, color: vec4<f32> };  // position.w kind, direction.w cone, color.w radius

@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> nodes: array<Node>;
@group(0) @binding(2) var<storage, read> tris: array<Tri>;
@group(0) @binding(3) var<storage, read> mats: array<Mat>;
@group(0) @binding(4) var<storage, read> lights: array<Light>;
@group(0) @binding(5) var<storage, read> glow: array<vec4<f32>>;  // running area, triangle number, instance number
@group(0) @binding(6) var<storage, read_write> image: array<vec4<f32>>;   // summed light, summed squared brightness
@group(0) @binding(7) var<storage, read_write> guide: array<vec4<f32>>;   // two per pixel: normal+depth, albedo
@group(0) @binding(8) var sky: texture_2d<f32>;
@group(0) @binding(9) var pictures: texture_2d_array<f32>;
@group(0) @binding(10) var smooth_repeat: sampler;
@group(0) @binding(11) var<storage, read> insts: array<Inst>;

const PI = 3.14159265358979;
var<private> state: u32;

fn random() -> f32 {
  state = state * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return f32((word >> 22u) ^ word) / 4294967296.0;
}
fn random2() -> vec2<f32> { let a = random(); return vec2(a, random()); }

const NONE = 0xffffffffu;
const ENTER = 0x80000000u;
struct Hit { t: f32, tri: u32, u: f32, v: f32, inst: u32 };

fn box_near(n: u32, o: vec3<f32>, inv: vec3<f32>, best: f32) -> f32 {
  let a = (nodes[n].lo - o) * inv;
  let b = (nodes[n].hi - o) * inv;
  let lo = min(a, b); let hi = max(a, b);
  let near = max(max(lo.x, lo.y), max(lo.z, 0.0));
  let far = min(min(hi.x, hi.y), min(hi.z, best));
  return select(1e30, near, near <= far * 1.00001);
}

fn safe_inverse(d: vec3<f32>) -> vec3<f32> { return 1.0 / select(d, vec3(1e-20), abs(d) < vec3(1e-20)); }
fn to_local(i: u32, p: vec3<f32>, w: f32) -> vec3<f32> {
  let q = vec4(p, w); return vec3(dot(insts[i].a0, q), dot(insts[i].a1, q), dot(insts[i].a2, q));
}
fn to_world(i: u32, p: vec3<f32>) -> vec3<f32> {
  let q = vec4(p, 1.0); return vec3(dot(insts[i].b0, q), dot(insts[i].b1, q), dot(insts[i].b2, q));
}

// Nearest hit. The upper tree holds objects, each of which has its own tree in its own space.
// ``only`` limits the search to one object.
fn trace(o: vec3<f32>, d: vec3<f32>, limit: f32, only: u32) -> Hit {
  var hit = Hit(limit, NONE, 0.0, 0.0, NONE);
  if (u.window.w == 0u) { return hit; }
  let inv0 = safe_inverse(d);
  var ro = o; var rd = d; var inv = inv0;
  var stack: array<u32, 64>;
  var top = 0; var base = 0; var n = 0u; var cur = NONE;
  if (only == NONE) { if (box_near(0u, o, inv, hit.t) > 1e29) { return hit; } }
  else {
    cur = only; n = insts[only].info.x;
    ro = to_local(only, o, 1.0); rd = to_local(only, d, 0.0); inv = safe_inverse(rd);
  }
  loop {
    let node = nodes[n];
    if (node.count > 0u) {
      if (cur == NONE) {
        for (var i = node.first; i < node.first + node.count; i++) { stack[top] = i | ENTER; top++; }
      } else {
        for (var i = node.first; i < node.first + node.count; i++) {
          let a = tris[i].p0.xyz;
          let e1 = tris[i].p1.xyz - a; let e2 = tris[i].p2.xyz - a;
          let p = cross(rd, e2);
          let det = dot(e1, p);
          if (abs(det) < 1e-18) { continue; }
          let s = (ro - a) / det;
          let bu = dot(s, p);
          let q = cross(s, e1);
          let bv = dot(rd, q);
          let t = dot(e2, q);
          if (bu >= 0.0 && bv >= 0.0 && bu + bv <= 1.0 && t > 0.0 && t < hit.t) { hit = Hit(t, i, bu, bv, cur); }
        }
      }
    } else {
      var near = node.first; var far = node.first + 1u;
      var tn = box_near(near, ro, inv, hit.t); var tf = box_near(far, ro, inv, hit.t);
      if (tf < tn) { let x = near; near = far; far = x; let y = tn; tn = tf; tf = y; }
      if (tn < 1e29) {
        if (tf < 1e29) { stack[top] = far; top++; }
        n = near;
        continue;
      }
    }
    var more = false;
    loop {
      if (top == 0) { break; }
      top--;
      let e = stack[top];
      if (cur != NONE && top < base) { cur = NONE; ro = o; rd = d; inv = inv0; }
      if ((e & ENTER) != 0u) {
        let i = e & 0x7fffffffu; let root = insts[i].info.x;
        let lo = to_local(i, o, 1.0); let ld = to_local(i, d, 0.0); let li = safe_inverse(ld);
        if (box_near(root, lo, li, hit.t) > 1e29) { continue; }
        cur = i; base = top; ro = lo; rd = ld; inv = li; n = root;
      } else { n = e; }
      more = true;
      break;
    }
    if (!more) { break; }
  }
  return hit;
}

struct Surface { p: vec3<f32>, ng: vec3<f32>, n: vec3<f32>, color: vec3<f32>, alpha: f32, emissive: vec3<f32>, metal: f32, rough: f32, ior: f32, outside: bool,
  shine: f32, sheen: f32, phase: bool, mat: u32 };  // shine scales the reflection; phase marks a point in fog

fn to_linear(c: vec3<f32>) -> vec3<f32> { return select(pow((c + 0.055) / 1.055, vec3(2.4)), c / 12.92, c <= vec3(0.04045)); }

fn height(uv: vec2<f32>, layer: i32, level: f32) -> f32 { return textureSampleLevel(pictures, smooth_repeat, uv, layer, level).a; }

fn surface(h: Hit, o: vec3<f32>, d: vec3<f32>) -> Surface {
  let t = tris[h.tri]; let i = h.inst;
  let w = 1.0 - h.u - h.v;
  let m = mats[insts[i].info.y];
  let p0 = to_world(i, t.p0.xyz); let p1 = to_world(i, t.p1.xyz); let p2 = to_world(i, t.p2.xyz);
  let nl = t.n0.xyz * w + t.n1.xyz * h.u + t.n2.xyz * h.v;
  var s: Surface;
  s.mat = insts[i].info.y; s.shine = 1.0; s.sheen = m.layers.y;
  s.p = p0 * w + p1 * h.u + p2 * h.v;
  s.ng = normalize(cross(p1 - p0, p2 - p0) * f32(i32(insts[i].info.z)));
  let nw = insts[i].a0.xyz * nl.x + insts[i].a1.xyz * nl.y + insts[i].a2.xyz * nl.z;  // normals turn with the inverse
  s.n = normalize(normalize(nw + s.ng * 1e-9) + s.ng * 1e-6);
  s.outside = dot(d, s.ng) < 0.0;
  if (m.extra.x > 0.0) { s.ng = s.n; s.outside = true; }  // thin strands are lit like the skin they grow from
  else if (!s.outside) { s.ng = -s.ng; s.n = -s.n; }
  s.color = m.color.rgb;
  s.metal = m.surface.x; s.rough = m.surface.y;
  if (m.surface.w >= 0.0) {
    let layer = i32(m.surface.w);
    let uv = vec2(t.p0.w * w + t.p1.w * h.u + t.p2.w * h.v, t.n0.w * w + t.n1.w * h.u + t.n2.w * h.v) / m.extra.z;
    let level = clamp(log2(max(h.t * u.lens.x * 512.0 / (f32(u.size.y) * m.extra.z) * 2.0, 1.0)), 0.0, 7.0);
    var c = textureSampleLevel(pictures, smooth_repeat, uv, layer, level);
    s.color = c.rgb;
    if (m.scatter.w > 0.0) {  // water also follows a wider relief, so puddles do not repeat with the tiles
      let wide = 0.6 * height(uv * 0.173 + 0.31, layer, level) + 0.4 * height(vec2(-uv.y, uv.x) * 0.291 + 0.17, layer, level);
      c.a = clamp(0.3 * c.a + 0.7 * (0.5 + (wide - 0.5) * 1.5), 0.0, 1.0);
    }
    let flood = smoothstep(m.scatter.w + 0.03, m.scatter.w - 0.03, c.a) * select(0.0, 1.0, m.scatter.w > 0.0) * smoothstep(0.5, 0.9, s.n.y);
    if (m.layers.w > 0.0 && flood < 1.0) {  // tilt the normal by the slope of the height picture
      let u1 = vec2(t.p1.w - t.p0.w, t.n1.w - t.n0.w) / m.extra.z; let u2 = vec2(t.p2.w - t.p0.w, t.n2.w - t.n0.w) / m.extra.z;
      let det = u1.x * u2.y - u1.y * u2.x;
      if (abs(det) > 1e-14) {
        let pu = ((p1 - p0) * u2.y - (p2 - p0) * u1.y) / det; let pv = ((p2 - p0) * u1.x - (p1 - p0) * u2.x) / det;
        let e = exp2(level) / 512.0;
        let hu = (height(uv + vec2(e, 0.0), layer, level) - height(uv - vec2(e, 0.0), layer, level)) / (2.0 * e) * m.layers.w * (1.0 - flood);
        let hv = (height(uv + vec2(0.0, e), layer, level) - height(uv - vec2(0.0, e), layer, level)) / (2.0 * e) * m.layers.w * (1.0 - flood);
        s.n = normalize(s.n - pu * hu / max(dot(pu, pu), 1e-12) - pv * hv / max(dot(pv, pv), 1e-12));
      }
    }
    let damp = select(0.0, smoothstep(m.scatter.w + 0.35, m.scatter.w, c.a), m.scatter.w > 0.0);
    s.color *= 1.0 - 0.55 * damp; s.rough = mix(s.rough * (1.0 - 0.5 * damp), 0.03, flood);
  }
  if (dot(s.n, d) > -0.02) { s.n = normalize(s.n - d * (dot(s.n, d) + 0.02)); }  // keep the shading normal toward the viewer
  if (t.tint.x != 0u) {
    s.color *= to_linear(unpack4x8unorm(t.tint.x).rgb * w + unpack4x8unorm(t.tint.y).rgb * h.u + unpack4x8unorm(t.tint.z).rgb * h.v);
  }
  s.alpha = m.color.w; s.emissive = m.emissive.rgb;
  s.rough = max(s.rough, 0.03); s.ior = m.surface.z;
  return s;
}

fn environment(d: vec3<f32>) -> vec3<f32> {
  let size = vec2<f32>(textureDimensions(sky));
  let uv = vec2(atan2(d.x, -d.z) / (2.0 * PI) + 0.5, acos(clamp(d.y, -1.0, 1.0)) / PI);
  return textureSampleLevel(sky, smooth_repeat, vec2(uv.x, clamp(uv.y, 0.5 / size.y, 1.0 - 0.5 / size.y)), 0.0).rgb * u.lens.w + u.ambient.rgb;
}

fn sky_seen(d: vec3<f32>) -> vec3<f32> {  // with the disc of the sun
  let edge = smoothstep(u.sun.w - 2e-5, u.sun.w + 2e-5, dot(d, u.sun.xyz));
  return environment(d) + u.sun_color.rgb * edge;
}

// --- fog -----------------------------------------------------------------------------------------------------

fn thickness(o: vec3<f32>, d: vec3<f32>, t: f32) -> f32 {
  let a = u.fog.x * exp(-max(o.y * u.fog.y, -1.0)); let k = d.y * u.fog.y;
  if (abs(k) * t < 1e-3) { return a * t; }
  return a * (1.0 - exp(-clamp(k * t, -20.0, 80.0))) / k;
}
fn clear(o: vec3<f32>, d: vec3<f32>, t: f32) -> f32 {  // share of light that gets through the fog
  if (u.fog.x <= 0.0 || (t > 1e20 && u.fog.y <= 0.0)) { return 1.0; }
  return exp(-thickness(o, d, min(t, u.fog.w)));
}
fn phase(c: f32) -> f32 { let g = u.fog.z; return (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * c, 1.5)); }

fn basis(n: vec3<f32>) -> mat3x3<f32> {
  let s = select(-1.0, 1.0, n.z >= 0.0);
  let a = -1.0 / (s + n.z); let b = n.x * n.y * a;
  return mat3x3(vec3(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3(b, s + n.y * n.y * a, -n.y), n);
}

fn spec_color(s: Surface) -> vec3<f32> { return mix(vec3(0.04), s.color, s.metal); }
fn fresnel_(s: Surface, c: f32) -> vec3<f32> { return fresnel(spec_color(s), c) * s.shine; }
fn fresnel(f0: vec3<f32>, c: f32) -> vec3<f32> { return f0 + (1.0 - f0) * pow(clamp(1.0 - c, 0.0, 1.0), 5.0); }
fn spec_chance(s: Surface, v: vec3<f32>) -> f32 {
  if (s.shine <= 0.0) { return 0.0; }
  let f = fresnel_(s, dot(s.n, v));
  let a = max(f.x, max(f.y, f.z)); let b = max(s.color.x, max(s.color.y, s.color.z)) * (1.0 - s.metal);
  return clamp(a / max(a + b, 1e-4), 0.1, 1.0);
}
fn g1(c: f32, a2: f32) -> f32 { return 2.0 * c / (c + sqrt(a2 + (1.0 - a2) * c * c)); }

struct Bsdf { f: vec3<f32>, pdf: f32 };  // f already includes the cosine
fn evaluate(s: Surface, v: vec3<f32>, l: vec3<f32>) -> Bsdf {
  if (s.phase) { let p = phase(-dot(v, l)); return Bsdf(vec3(p), 1e-6); }
  let nl = dot(s.n, l); let nv = max(dot(s.n, v), 1e-4);
  if (nl <= 0.0 || dot(s.ng, l) <= 0.0) { return Bsdf(vec3(0.0), 0.0); }
  let h = normalize(l + v);
  let nh = max(dot(s.n, h), 0.0); let vh = max(dot(v, h), 0.0);
  let a = s.rough * s.rough; let a2 = a * a;
  let k = nh * nh * (a2 - 1.0) + 1.0;
  let d = a2 / (PI * k * k);
  let f = fresnel_(s, vh);
  let spec = f * d * g1(nl, a2) * g1(nv, a2) / (4.0 * nv);
  let fuzz = s.sheen * pow(1.0 - vh, 3.0) * mix(vec3(1.0), s.color, 0.6);
  let diff = ((1.0 - f) * s.color / PI + fuzz * 0.6) * (1.0 - s.metal) * nl;
  let p = spec_chance(s, v);
  return Bsdf(spec + diff, p * d * g1(nv, a2) / (4.0 * nv) + (1.0 - p) * nl / PI);
}

fn sample_half(s: Surface, v: vec3<f32>) -> vec3<f32> {  // visible GGX normals (Heitz 2018)
  let b = basis(s.n);
  let a = s.rough * s.rough;
  let e = v * b;
  let vh = normalize(vec3(a * e.x, a * e.y, max(e.z, 1e-4)));
  let len = vh.x * vh.x + vh.y * vh.y;
  let t1 = select(vec3(1.0, 0.0, 0.0), vec3(-vh.y, vh.x, 0.0) / sqrt(len), len > 1e-12);
  let t2 = cross(vh, t1);
  let r = random2();
  let q = sqrt(r.x); let phi = 2.0 * PI * r.y;
  let x = q * cos(phi);
  let m = 0.5 * (1.0 + vh.z);
  let y = (1.0 - m) * sqrt(max(0.0, 1.0 - x * x)) + m * q * sin(phi);
  let n = x * t1 + y * t2 + sqrt(max(0.0, 1.0 - x * x - y * y)) * vh;
  return b * normalize(vec3(a * n.x, a * n.y, max(n.z, 1e-6)));
}

fn on_disk() -> vec2<f32> { let r = random2(); return sqrt(r.x) * vec2(cos(2.0 * PI * r.y), sin(2.0 * PI * r.y)); }

// how much light passes from p along d: see-through objects let part of it through
fn visible(p: vec3<f32>, d: vec3<f32>, reach: f32) -> vec3<f32> {
  var o = p; var left = reach; var pass_ = vec3(1.0);
  for (var i = 0; i < 6; i++) {
    let h = trace(o, d, left, NONE);
    if (h.tri == NONE) { return pass_; }
    let m = mats[insts[h.inst].info.y];
    if (m.surface.z > 0.0) { pass_ *= mix(vec3(1.0), m.color.rgb, 0.35) * 0.92; }
    else if (m.color.w < 1.0) { pass_ *= 1.0 - m.color.w; }
    else { return vec3(0.0); }
    let step = h.t * 1.0001 + 1e-4;
    o += d * step; left -= step;
    if (left <= 0.0) { return pass_; }
  }
  return vec3(0.0);
}

fn direct(s: Surface, v: vec3<f32>, start: vec3<f32>) -> vec3<f32> {
  var sum = vec3(0.0);
  for (var i = 0u; i < u32(u.top.w); i++) {
    let g = lights[i];
    var l: vec3<f32>; var reach = 1e30; var power = g.color.rgb;
    if (g.position.w == 0.0) {
      let b = basis(-g.direction.xyz); let r = on_disk() * g.color.w;
      l = normalize(b * vec3(r, 1.0));
    } else {
      let c = basis(normalize(g.position.xyz - s.p)); let r = on_disk() * g.color.w;
      let to = g.position.xyz + c * vec3(r, 0.0) - start;
      let d2 = max(dot(to, to), 1e-6);
      l = to / sqrt(d2); reach = sqrt(d2) * 0.999; power /= d2;
      if (g.position.w == 2.0) {
        let c0 = cos(g.direction.w);
        power *= smoothstep(c0, cos(g.direction.w * 0.7), dot(-l, g.direction.xyz));
      }
    }
    let b = evaluate(s, v, l);
    if (max(b.f.x, max(b.f.y, b.f.z)) > 0.0 && max(power.x, max(power.y, power.z)) > 1e-5) { sum += b.f * power * visible(start, l, reach) * clear(start, l, reach); }
  }
  let count = u32(u.bottom.w);
  if (count > 0u) {  // one random spot on a glowing surface
    let pick = random() * u.ambient.w;
    var lo = 0u; var hi = count - 1u;
    while (lo < hi) { let mid = (lo + hi) / 2u; if (glow[mid].x < pick) { lo = mid + 1u; } else { hi = mid; } }
    let t = tris[u32(glow[lo].y)]; let gi = u32(glow[lo].z);
    let p0 = to_world(gi, t.p0.xyz); let p1 = to_world(gi, t.p1.xyz); let p2 = to_world(gi, t.p2.xyz);
    let r = random2(); let q = sqrt(r.x);
    let to = p0 * (1.0 - q) + p1 * q * (1.0 - r.y) + p2 * q * r.y - start;
    let d2 = max(dot(to, to), 1e-8); let dist = sqrt(d2); let l = to / dist;
    let c = abs(dot(normalize(cross(p1 - p0, p2 - p0)), l));
    let b = evaluate(s, v, l);
    if (b.pdf > 0.0 && c > 1e-5) {
      let pdf = d2 / (c * u.ambient.w);
      sum += b.f * mats[insts[gi].info.y].emissive.rgb / pdf * (pdf * pdf / (pdf * pdf + b.pdf * b.pdf)) * visible(start, l, dist * 0.999) * clear(start, l, dist);
    }
  }
  return sum;
}

fn limit(x: vec3<f32>, most: f32) -> vec3<f32> {  // rare very bright paths would leave white dots
  let peak = max(x.x, max(x.y, x.z));
  if (!(peak >= 0.0)) { return vec3(0.0); }
  return x * min(1.0, most / max(peak, 1e-9));
}

// light scattered toward the viewer by the fog between o and o + d * t, with ``tau`` its thickness
fn glow_of_fog(o: vec3<f32>, d: vec3<f32>, tau: f32) -> vec3<f32> {
  let share = 1.0 - exp(-tau);
  let part = -log(1.0 - random() * share);
  let a = u.fog.x * exp(-max(o.y * u.fog.y, -1.0)); let k = d.y * u.fog.y;
  var t = part / a;
  if (abs(k) * t > 1e-3) { t = -log(max(1.0 - part * k / a, 1e-9)) / k; }
  var s: Surface;
  s.p = o + d * t; s.phase = true;
  var sum = direct(s, -d, s.p);
  let r = random2(); let g = u.fog.z;  // and one look at the surroundings
  var c = 1.0 - 2.0 * r.x;
  if (abs(g) > 1e-3) { let q = (1.0 - g * g) / (1.0 - g + 2.0 * g * r.x); c = (1.0 + g * g - q * q) / (2.0 * g); }
  let si = sqrt(max(0.0, 1.0 - c * c));
  let l = basis(d) * vec3(si * cos(2.0 * PI * r.y), si * sin(2.0 * PI * r.y), c);
  sum += environment(l) * visible(s.p, l, 1e30) * clear(s.p, l, 1e30);
  return sum * share * u.mist.rgb;
}

// Skin, wax, leaves: light enters, wanders inside the object and leaves somewhere nearby.
// The surface becomes the exit point; the result is the share of light that is left.
fn wander(s: ptr<function, Surface>, inst: u32, radius: vec3<f32>) -> vec3<f32> {
  let c = clamp((*s).color, vec3(0.001), vec3(0.98));
  let alpha = 1.0 - exp(-5.09406 * c + 2.61188 * c * c - 4.31805 * c * c * c);
  let q = c - 0.8;
  let sigma = 1.0 / (max(radius, vec3(1e-5)) * (1.9 - c + 3.5 * q * q));
  let r0 = on_disk();
  var p = (*s).p - (*s).ng * 2e-5;
  var d = basis(-(*s).n) * vec3(r0, sqrt(max(0.0, 1.0 - dot(r0, r0))));
  var left = vec3(1.0);
  for (var i = 0; i < 40; i++) {
    let t = -log(max(1.0 - random(), 1e-9)) / sigma[min(u32(random() * 3.0), 2u)];
    let h = trace(p, d, t, inst);
    if (h.tri != NONE) {
      let w = exp(-sigma * h.t);
      left *= w / max((w.x + w.y + w.z) / 3.0, 1e-12);
      let e = surface(h, p, d);
      let out = !e.outside;
      (*s).p = e.p; (*s).ng = select(e.ng, -e.ng, out); (*s).n = select(e.n, -e.n, out);
      (*s).color = vec3(1.0); (*s).shine = 0.0; (*s).metal = 0.0; (*s).sheen = 0.0;
      return left;
    }
    let w = sigma * exp(-sigma * t);
    left *= alpha * w / max((w.x + w.y + w.z) / 3.0, 1e-12);
    p += d * t;
    let z = 1.0 - 2.0 * random(); let a = 2.0 * PI * random(); let si = sqrt(max(0.0, 1.0 - z * z));
    d = vec3(si * cos(a), si * sin(a), z);
    if (i > 4) {
      let keep = clamp(max(left.x, max(left.y, left.z)), 0.05, 1.0);
      if (random() > keep) { return vec3(0.0); }
      left /= keep;
    }
  }
  return vec3(0.0);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let px = vec2(id.x, id.y + u.window.x);
  if (px.x >= u.size.x || px.y >= u.size.y || id.y >= u.window.y) { return; }
  let slot = px.y * u.size.x + px.x;
  state = (slot * 1973u + u.size.z * 9277u + u.window.z * 26699u) | 1u;
  random();
  let jitter = random2() - 0.5;
  let screen = (vec2<f32>(px) + 0.5 + jitter * 1.1) / vec2<f32>(u.size.xy) * 2.0 - 1.0;
  let look = vec3(screen.x * u.lens.x * f32(u.size.x) / f32(u.size.y), -screen.y * u.lens.x, -1.0);
  var o = vec3(0.0); var d = look;
  if (u.lens.y > 0.0) { o = vec3(on_disk() * u.lens.y, 0.0); d = look * u.lens.z - o; }
  o = (u.camera * vec4(o, 1.0)).xyz;
  d = normalize((u.camera * vec4(d, 0.0)).xyz);
  let backdrop = mix(u.top.rgb, u.bottom.rgb, (screen.y + 1.0) / 2.0);

  var light = vec3(0.0); var haze = vec3(0.0); var carry = vec3(1.0);
  var straight = true; var last_pdf = -1.0;  // -1: the ray came from the camera, a mirror or glass
  var seen = false; var normal = vec4(0.0, 0.0, 0.0, 1e6); var albedo = vec3(1.0);
  var bounce = 0u; var steps = 0u;
  loop {
    steps++;
    if (steps > u.size.w * 3u + 8u) { break; }
    let h = trace(o, d, 1e30, NONE);
    let most = select(12.0, 40.0, bounce <= 1u);
    if (u.fog.x > 0.0) {
      if (last_pdf < 0.0) {
        let tau = thickness(o, d, min(h.t, u.fog.w));
        let g = limit(carry * glow_of_fog(o, d, tau), 12.0);
        if (straight) { haze += g; } else { light += g; }
        carry *= exp(-tau);
      } else { carry *= clear(o, d, h.t); }
    }
    if (h.tri == NONE) {
      var c = environment(d);
      if (straight && u.mist.w < 0.5) { c = backdrop; } else if (last_pdf < 0.0) { c = sky_seen(d); }
      light += limit(carry * c, most);
      break;
    }
    var s = surface(h, o, d);
    let gap = 1e-4 * max(1.0, length(s.p) * 0.05) + 2e-5;
    if (s.ior <= 0.0 && random() >= s.alpha) { o = s.p + d * gap; continue; }  // see-through: carry on
    let v = -d;
    if (!seen) {
      seen = true; normal = vec4(s.n, distance(o, s.p));
      albedo = select(max(mix(s.color * (1.0 - s.metal) + spec_color(s) * 0.5, vec3(1.0), 0.02), vec3(0.02)), vec3(1.0), s.ior > 0.0 || dot(s.emissive, vec3(1.0)) > 0.0);
    }
    if (dot(s.emissive, vec3(1.0)) > 0.0) {
      var w = 1.0;
      if (last_pdf > 0.0 && u.ambient.w > 0.0) {
        let pdf = h.t * h.t / (max(abs(dot(s.ng, d)), 1e-5) * u.ambient.w);
        w = last_pdf * last_pdf / (last_pdf * last_pdf + pdf * pdf);
      }
      light += limit(carry * s.emissive * w, most);
    }
    if (bounce >= u.size.w) { break; }
    bounce++;
    straight = false;
    if (s.ior > 0.0) {  // glass: reflect or bend through
      let half_ = select(sample_half(s, v), s.n, s.rough < 0.06);
      let c = clamp(dot(v, half_), 0.0, 1.0);
      let eta = select(s.ior, 1.0 / s.ior, s.outside);
      let k = 1.0 - eta * eta * (1.0 - c * c);
      let r0 = pow((s.ior - 1.0) / (s.ior + 1.0), 2.0);
      let inner = select(sqrt(max(k, 0.0)), c, s.outside);
      let f = select(r0 + (1.0 - r0) * pow(1.0 - inner, 5.0), 1.0, k <= 0.0);
      if (random() < f) { d = reflect(d, half_); o = s.p + s.ng * gap; }
      else { d = normalize(eta * d + (eta * c - sqrt(k)) * half_); o = s.p - s.ng * gap; carry *= sqrt(s.color); }
      last_pdf = -1.0;
    } else {
      let m = mats[s.mat];
      var view = v;
      var coated = false;
      if (m.layers.x > 0.0) {  // clear varnish on top
        let f = m.layers.x * (0.04 + 0.96 * pow(clamp(1.0 - dot(s.n, v), 0.0, 1.0), 5.0));
        let q = clamp(f, 0.15, 0.85);
        if (random() < q) { coated = true; carry *= f / q; s.metal = 1.0; s.color = vec3(1.0); s.sheen = 0.0; s.rough = m.extra.y; }
        else { carry *= (1.0 - f) / (1.0 - q); }
      }
      if (m.layers.z > 0.0 && !coated) {
        let q = m.layers.z * (1.0 - spec_chance(s, v));
        if (random() < q) {
          carry *= (1.0 - fresnel_(s, dot(s.n, v))) * m.layers.z / q;
          carry *= wander(&s, h.inst, m.scatter.rgb);
          view = s.n;
          if (max(carry.x, max(carry.y, carry.z)) <= 0.0) { break; }
        } else { carry /= 1.0 - q; s.color *= 1.0 - m.layers.z; }
      }
      let start = s.p + s.ng * gap;
      light += limit(carry * direct(s, view, start), most);
      var l: vec3<f32>;
      if (random() < spec_chance(s, view)) { l = reflect(-view, sample_half(s, view)); }
      else { let r = on_disk(); l = basis(s.n) * vec3(r, sqrt(max(0.0, 1.0 - dot(r, r)))); }
      let b = evaluate(s, view, l);
      if (b.pdf <= 1e-9) { break; }
      carry *= b.f / b.pdf; last_pdf = b.pdf; o = start; d = l;
    }
    if (bounce > 2u) {  // end weak paths early
      let q = clamp(max(carry.x, max(carry.y, carry.z)), 0.05, 0.95);
      if (random() > q) { break; }
      carry /= q;
    }
  }
  let lum = dot(light, vec3(0.2126, 0.7152, 0.0722));
  if (u.size.z == 0u) { image[slot] = vec4(0.0); image[slot + u.more.x] = vec4(0.0); guide[slot * 2u] = vec4(0.0); guide[slot * 2u + 1u] = vec4(0.0); }
  image[slot] += vec4(light, lum * lum);
  let foggy = dot(haze, vec3(0.2126, 0.7152, 0.0722));
  if (u.fog.x > 0.0) { image[slot + u.more.x] += vec4(haze, foggy * foggy); }
  guide[slot * 2u] += vec4(normal.xyz, min(normal.w, 1e6));
  guide[slot * 2u + 1u] += vec4(albedo, 1.0);
}
