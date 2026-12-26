// Edge-preserving smoothing (a-trous): averages neighbours that lie on the same surface.

struct Params { size: vec4<u32>, tune: vec4<f32> };  // width, height, step, pass; samples, strength
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> source: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> guide: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> target_: array<vec4<f32>>;

fn albedo(i: u32) -> vec3<f32> { return max(guide[i * 2u + 1u].rgb / u.tune.x, vec3(0.02)); }
// the first pass turns the sums into light without surface colour, plus the variance of the mean
fn load(i: u32) -> vec4<f32> {
  if (u.size.w != 0u) { return source[i]; }
  let c = source[i] / u.tune.x;
  let l = dot(c.rgb, vec3(0.2126, 0.7152, 0.0722));
  let a = dot(albedo(i), vec3(0.2126, 0.7152, 0.0722));
  return vec4(c.rgb / albedo(i), max(c.w - l * l, 0.0) / u.tune.x / (a * a));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= u.size.x || id.y >= u.size.y) { return; }
  let at = id.y * u.size.x + id.x;
  let c = load(at);
  let g = guide[at * 2u] / u.tune.x;
  let lc = dot(c.rgb, vec3(0.2126, 0.7152, 0.0722));
  var spread = 0.0; var ws = 0.0;  // noise level, averaged over 3 x 3 pixels
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let q = clamp(vec2<i32>(id.xy) + vec2(x, y), vec2(0), vec2<i32>(u.size.xy) - 1);
    let w = f32((2 - abs(x)) * (2 - abs(y)));
    spread += w * load(u32(q.y) * u.size.x + u32(q.x)).w; ws += w;
  } }
  let sigma = u.tune.y * sqrt(max(spread / ws, 0.0)) + 1e-4;
  var sum = vec3(0.0); var total = 0.0; var var_sum = 0.0;
  let kernel = array<f32, 3>(0.375, 0.25, 0.0625);
  for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) {
    let q = vec2<i32>(id.xy) + vec2(x, y) * i32(u.size.z);
    if (q.x < 0 || q.y < 0 || q.x >= i32(u.size.x) || q.y >= i32(u.size.y)) { continue; }
    let i = u32(q.y) * u.size.x + u32(q.x);
    let s = load(i); let h = guide[i * 2u] / u.tune.x;
    let same = pow(max(dot(normalize(g.xyz + 1e-6), normalize(h.xyz + 1e-6)), 0.0), 48.0);
    let flat_ = length(vec2(f32(x), f32(y))) * f32(u.size.z);
    let near = exp(-abs(g.w - h.w) / (0.004 * g.w * flat_ + 1e-4));
    let like = exp(-abs(dot(s.rgb, vec3(0.2126, 0.7152, 0.0722)) - lc) / sigma);
    let edge = exp(-8.0 * distance(albedo(i), albedo(at)));
    let w = kernel[abs(x)] * kernel[abs(y)] * same * near * like * edge + select(0.0, 1e-6, x == 0 && y == 0);
    sum += s.rgb * w; var_sum += s.w * w * w; total += w;
  } }
  target_[at] = vec4(sum / total, var_sum / (total * total));
}
