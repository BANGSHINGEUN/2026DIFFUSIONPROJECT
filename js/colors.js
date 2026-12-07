// One colour scheme for the whole essay.
export const VEC = {
  cond: '#299765',   // conditional score s_c (green)
  uncond: '#CB6255', // unconditional score s_u (red)
  guid: '#397FC5',   // guidance G = s_c - s_u (blue)
  cfg: '#9865C4',    // CFG score (purple)
};
// Class regions follow the upstream figure: target in orange, the other class in grey.
export const TARGET = { fill: 'rgba(255, 204, 153, 0.75)', line: '#c9824f' };
export const OTHER = { fill: 'rgba(222, 222, 222, 0.85)', line: '#a8a8a8' };
export const PARTICLE = 'rgba(25, 25, 25, 0.72)';
export const TRAIL = 'rgba(40, 40, 40, 0.10)';
export const SELECTED = '#111111';
export const SELECTED_TRAIL = 'rgba(17, 17, 17, 0.85)';
