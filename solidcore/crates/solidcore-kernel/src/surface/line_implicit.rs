//! Where a line meets a cylinder, cone, sphere or torus, from the surface's implicit equation
//! ([`Implicit`]) in closed form: a quadratic for the quadrics, a depressed quartic for the
//! torus, whose real roots are isolated between the roots of its derivatives and found by
//! bisection to the last bit.
//!
//! Not upstream: SMLib's `GlobalLineIntersect` has no analytic override but the plane's; every
//! other kind runs its leaf solves. [`crate::surface::surface::Surface::global_line_intersect`]
//! takes these crossings for the kinds whose implicit surface is the surface's whole definition.
//!
//! Each crossing is a parameter of the line `origin + s * unit` (`unit` of length 1). A line
//! that passes the surface within the distance tolerance without crossing it, or crosses it
//! twice within that distance, *touches* it there: one meet at the closest approach. A line
//! that lies on the surface (a cylinder's or cone's ruling) is [`LineMeets::Coincident`]: its
//! ranges are the general solve's to make.
//!
//! Deviations: none (no upstream counterpart). No recursion; every search has a fixed bound
//! (`BISECTIONS` halvings).

use crate::math::Vec3;
use crate::surface::implicit::Implicit;

/// Halvings of a bracket: from any finite bracket to adjacent doubles (2^-64 of the widest
/// span the line can cross, the surface's bounding sphere, is below one ulp of it).
const BISECTIONS: usize = 200;

/// One place a line meets a surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Meet {
    /// The line parameter, along the unit direction.
    pub s: f64,
    /// The line touches the surface here (closest approach within the tolerance) rather than
    /// crossing it.
    pub touch: bool,
}

/// What a line has in common with a surface.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum LineMeets {
    /// It lies on the surface (within the tolerance) along its whole length.
    Coincident,
    /// It meets the surface at these parameters, in increasing order (none: it misses).
    At(Vec<Meet>),
}

/// The meets of the line `origin + s * unit` (`unit` of length 1) with the whole implicit
/// surface `surface` (both nappes of a cone, the whole torus), within the distance `tol`.
#[must_use]
pub(crate) fn line_meets(surface: &Implicit, origin: Vec3, unit: Vec3, tol: f64) -> LineMeets {
    let tol = tol.abs();
    match *surface {
        Implicit::Plane { origin: o, normal } => {
            let along = unit.dot(normal);
            let off = (origin - o).dot(normal);
            if along.abs() <= f64::EPSILON {
                return if off.abs() <= tol {
                    LineMeets::Coincident
                } else {
                    LineMeets::At(Vec::new())
                };
            }
            LineMeets::At(vec![Meet {
                s: -off / along,
                touch: false,
            }])
        }
        Implicit::Sphere { centre, radius } => {
            let (q, s0) = nearest_on_line(origin, unit, centre);
            let d = (q - centre).length();
            LineMeets::At(pair(s0, d, radius, 1.0, tol))
        }
        Implicit::Cone {
            origin: o,
            axis,
            radius,
            tan_angle: 0.0,
        } => cylinder(origin, unit, o, axis, radius, tol),
        Implicit::Cone {
            origin: o,
            axis,
            radius,
            tan_angle,
        } => cone(surface, origin, unit, o, axis, radius, tan_angle, tol),
        Implicit::Torus {
            centre,
            axis,
            major,
            minor,
        } => torus(surface, origin, unit, centre, axis, major, minor, tol),
    }
}

/// How far `x` is from the whole surface `surface`: [`Implicit::distance`], except for a
/// cone, where the whole surface is both nappes (the full lines through the apex) and the
/// distance is to the nearer, `|rho - |r + t h|| / sqrt(1 + t^2)` in `x`'s meridian plane
/// (`Implicit::distance` measures to the nappe `rho = r + t h` alone).
#[must_use]
pub(crate) fn whole_distance(surface: &Implicit, x: Vec3) -> f64 {
    match *surface {
        Implicit::Cone {
            origin,
            axis,
            radius,
            tan_angle,
        } if tan_angle != 0.0 => {
            let v = x - origin;
            let h = v.dot(axis);
            let rho = (v - axis * h).length();
            (rho - (radius + tan_angle * h).abs()).abs() / (1.0 + tan_angle * tan_angle).sqrt()
        }
        _ => surface.distance(x),
    }
}

/// Whether the line `origin + s * unit` (`unit` of length 1) over `s` in `[lo, hi]` (either end
/// infinite: the line runs on that way) stays farther than `tol` from the whole surface
/// `surface`, with room to spare: no meet within `4 tol` plus the rounding of the surface's
/// size ([`line_meets`] at that reach) lies in `[lo, hi]`, and each finite end is farther
/// than that reach. Between the meets the distance along the line has no closest approach
/// within the reach (it would be a meet), so within `[lo, hi]` it is least at an end. A line
/// on the surface is never a miss.
#[must_use]
pub(crate) fn proves_miss(
    surface: &Implicit,
    origin: Vec3,
    unit: Vec3,
    [lo, hi]: [f64; 2],
    tol: f64,
) -> bool {
    // (false for a NaN end or tolerance too: no miss is proved then)
    let ordered = lo <= hi && tol >= 0.0;
    if !ordered {
        return false;
    }
    let reach = 4.0 * tol + 64.0 * f64::EPSILON * (1.0 + size(surface) + origin.length());
    let LineMeets::At(meets) = line_meets(surface, origin, unit, reach) else {
        return false;
    };
    if meets.iter().any(|m| !(m.s < lo || m.s > hi)) {
        return false;
    }
    [lo, hi]
        .into_iter()
        .filter(|s| s.is_finite())
        .all(|s| whole_distance(surface, origin + unit * s) > reach)
}

/// The scale of a surface's coordinates: its origin's distance from the world's, plus its radii.
fn size(surface: &Implicit) -> f64 {
    match *surface {
        Implicit::Plane { origin, .. } => origin.length(),
        Implicit::Cone { origin, radius, .. } => origin.length() + radius.abs(),
        Implicit::Sphere { centre, radius } => centre.length() + radius.abs(),
        Implicit::Torus {
            centre,
            major,
            minor,
            ..
        } => centre.length() + major.abs() + minor.abs(),
    }
}

/// The point of the line nearest `p`, and its parameter.
fn nearest_on_line(origin: Vec3, unit: Vec3, p: Vec3) -> (Vec3, f64) {
    let s = (p - origin).dot(unit);
    (origin + unit * s, s)
}

/// The meets about `s0` of a line whose closest approach to a round surface's centre (or
/// axis, in projection) is `d`, where the surface is the set at distance `r` from it and the
/// line runs `speed` (in projection) per unit of `s`: two crossings `s0 -+ sqrt(r^2 - d^2) /
/// speed` inside; one touch at `s0` when tangent or passing outside within `tol`; none
/// beyond.
fn pair(s0: f64, d: f64, r: f64, speed: f64, tol: f64) -> Vec<Meet> {
    if d >= r {
        return if d - r <= tol {
            vec![Meet { s: s0, touch: true }]
        } else {
            Vec::new()
        };
    }
    // (r - d)(r + d), not r^2 - d^2: no cancellation near the touch
    let half = ((r - d) * (r + d)).sqrt() / speed;
    vec![
        Meet {
            s: s0 - half,
            touch: false,
        },
        Meet {
            s: s0 + half,
            touch: false,
        },
    ]
}

/// A cylinder of radius `r` about the unit `axis` through `o`: in the plane across the axis the
/// line is a line of speed `|unit across|` and the cylinder a circle.
fn cylinder(origin: Vec3, unit: Vec3, o: Vec3, axis: Vec3, r: f64, tol: f64) -> LineMeets {
    let across = unit - axis * unit.dot(axis);
    let w = (origin - o) - axis * (origin - o).dot(axis);
    let speed = across.length();
    if speed <= f64::EPSILON {
        // parallel to the axis: on the cylinder all along, or never on it
        return if (w.length() - r).abs() <= tol {
            LineMeets::Coincident
        } else {
            LineMeets::At(Vec::new())
        };
    }
    let s0 = -w.dot(across) / (speed * speed);
    let d = (w + across * s0).length();
    LineMeets::At(pair(s0, d, r, speed, tol))
}

/// A cone (radius `r + t h` at height `h` along the unit `axis` from `o`): the quadratic
/// `|X_across|^2 - (r + t h)^2 = a s^2 + 2 b s + c` along the line, with its parameters taken
/// from the line's point nearest `o` (small coefficients, no cancellation from a far origin).
#[allow(clippy::too_many_arguments)]
fn cone(
    surface: &Implicit,
    origin: Vec3,
    unit: Vec3,
    o: Vec3,
    axis: Vec3,
    r: f64,
    t: f64,
    tol: f64,
) -> LineMeets {
    let (q, sq) = nearest_on_line(origin, unit, o);
    let w = q - o;
    let (wa, ua) = (w.dot(axis), unit.dot(axis));
    let rw = r + t * wa;
    let a = 1.0 - ua * ua - t * t * ua * ua;
    let b = w.dot(unit) - wa * ua - t * rw * ua;
    let c = w.length_squared() - wa * wa - rw * rw;
    // the scale of the coefficients' rounding: |X|^2 at the line's point nearest the apex
    // origin, and the radius there
    let scale = w.length_squared() + rw * rw + 1.0;
    let on = |s: f64| whole_distance(surface, q + unit * s) <= tol;
    if a.abs() <= 8.0 * f64::EPSILON {
        // along a ruling's direction: linear (or nothing, or the ruling itself)
        if b.abs() <= 8.0 * f64::EPSILON * scale.sqrt() {
            return if on(0.0) && on(1.0) && on(-1.0) {
                LineMeets::Coincident
            } else {
                LineMeets::At(Vec::new())
            };
        }
        return LineMeets::At(vec![Meet {
            s: sq - c / (2.0 * b),
            touch: false,
        }]);
    }
    let disc = b * b - a * c;
    // the extremum of the quadratic: where a near miss is closest (a tangent's double root)
    let mid = -b / a;
    if disc <= 0.0 {
        return LineMeets::At(if on(mid) {
            vec![Meet {
                s: sq + mid,
                touch: true,
            }]
        } else {
            Vec::new()
        });
    }
    let root = disc.sqrt();
    // the larger root by addition, the other from the product c / a: no cancellation
    let big = -(b + b.signum() * root) / a;
    let small = if big == 0.0 { 0.0 } else { c / (a * big) };
    let (s1, s2) = if big < small {
        (big, small)
    } else {
        (small, big)
    };
    LineMeets::At(vec![
        Meet {
            s: sq + s1,
            touch: false,
        },
        Meet {
            s: sq + s2,
            touch: false,
        },
    ])
}

/// A depressed quartic `s^4 + b s^2 + c s + d` and its derivatives.
#[derive(Clone, Copy)]
struct Quartic {
    b: f64,
    c: f64,
    d: f64,
}

impl Quartic {
    fn at(self, s: f64) -> f64 {
        let s2 = s * s;
        (s2 + self.b) * s2 + self.c * s + self.d
    }
    fn slope(self, s: f64) -> f64 {
        (4.0 * s * s + 2.0 * self.b) * s + self.c
    }
}

/// The zero of `f` in `[lo, hi]`, where `f(lo)` and `f(hi)` differ in sign (or one is zero):
/// halved `BISECTIONS` times at most, stopping when the bracket holds no double between.
fn bisect(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    let mut flo = f(lo);
    if flo == 0.0 {
        return lo;
    }
    if f(hi) == 0.0 {
        return hi;
    }
    for _ in 0..BISECTIONS {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        let fm = f(mid);
        if fm == 0.0 {
            return mid;
        }
        if (fm < 0.0) == (flo < 0.0) {
            lo = mid;
            flo = fm;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// The points of `[lo, hi]` that split it into stretches where `f` is monotone, given the
/// zeros of its derivative there: `lo`, those zeros, `hi`.
fn stretches(lo: f64, hi: f64, turns: &[f64]) -> Vec<f64> {
    let mut at = vec![lo];
    at.extend(turns.iter().copied().filter(|&x| x > lo && x < hi));
    at.push(hi);
    at
}

/// The zeros of `f` in `[lo, hi]`, which is monotone between consecutive `ends`.
fn zeros_between(f: impl Fn(f64) -> f64 + Copy, ends: &[f64]) -> Vec<f64> {
    let mut out: Vec<f64> = Vec::new();
    for w in ends.windows(2) {
        let (Some(&a), Some(&b)) = (w.first(), w.get(1)) else {
            continue;
        };
        let (fa, fb) = (f(a), f(b));
        if (fa <= 0.0 && fb >= 0.0) || (fa >= 0.0 && fb <= 0.0) {
            let z = bisect(f, a, b);
            if out.last().is_none_or(|&l| z > l) {
                out.push(z);
            }
        }
    }
    out
}

/// A torus of major radius `big` and minor `small` about the unit `axis` through `centre`.
/// From the line's point nearest the centre `q` (so `|X|^2 = |w|^2 + s^2`, `w = q - centre`)
/// and `h = h0 + s ha`, the implicit equation along the line is the depressed quartic
/// `(s^2 + m)^2 - 4 R^2 ((1 - ha^2) s^2 - 2 h0 ha s + |w|^2 - h0^2)`, `m = |w|^2 + R^2 - r^2`.
/// Its roots lie within the torus's bounding sphere; the stretches between the zeros of its
/// derivatives are monotone, so each holds at most one root, found by bisection. A local
/// extremum of the quartic where the line comes within `tol` of the surface without crossing
/// it is a touch.
#[allow(clippy::too_many_arguments)]
fn torus(
    surface: &Implicit,
    origin: Vec3,
    unit: Vec3,
    centre: Vec3,
    axis: Vec3,
    big: f64,
    small: f64,
    tol: f64,
) -> LineMeets {
    let (q, sq) = nearest_on_line(origin, unit, centre);
    let w = q - centre;
    let w2 = w.length_squared();
    let reach = big + small + tol;
    if w2 > reach * reach {
        return LineMeets::At(Vec::new());
    }
    let span = (reach * reach - w2).sqrt();
    let (h0, ha) = (w.dot(axis), unit.dot(axis));
    let r2 = big * big;
    let m = w2 + r2 - small * small;
    let p = Quartic {
        b: 2.0 * m - 4.0 * r2 * (1.0 - ha * ha),
        c: 8.0 * r2 * h0 * ha,
        d: m * m - 4.0 * r2 * (w2 - h0 * h0),
    };
    // p'' = 12 s^2 + 2b: p' turns at -+sqrt(-b / 6); p' is monotone between, so its zeros
    // (p's turns) are bracketed there; p is monotone between its turns
    let bends: Vec<f64> = if p.b < 0.0 {
        let x = (-p.b / 6.0).sqrt();
        vec![-x, x]
    } else {
        Vec::new()
    };
    let turns = zeros_between(|s| p.slope(s), &stretches(-span, span, &bends));
    let roots = zeros_between(|s| p.at(s), &stretches(-span, span, &turns));
    let on = |s: f64| surface.distance(q + unit * s) <= tol;
    let mut meets: Vec<Meet> = Vec::new();
    // A turn of the quartic (a closest approach along the line) within the tolerance with no
    // root about it is a near miss: a touch. Roots about it (a graze, a tangent's double
    // root found as two) are crossings, as the general solve reports them; where the line
    // stays within the tolerance from the turn to a root, the turn adds nothing.
    for &turn in &turns {
        if !on(turn) {
            continue;
        }
        let grazed = roots.iter().any(|&x| x == turn || on(0.5 * (x + turn)));
        if !grazed {
            meets.push(Meet {
                s: sq + turn,
                touch: true,
            });
        }
    }
    for &x in &roots {
        meets.push(Meet {
            s: sq + x,
            touch: false,
        });
    }
    meets.sort_by(|a, b| a.s.total_cmp(&b.s));
    meets.dedup_by(|a, b| a.s == b.s);
    LineMeets::At(meets)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(x: f64, y: f64, z: f64) -> Vec3 {
        Vec3::new(x, y, z)
    }

    fn ss(m: &LineMeets) -> Vec<(f64, bool)> {
        match m {
            LineMeets::Coincident => panic!("coincident"),
            LineMeets::At(v) => v.iter().map(|m| (m.s, m.touch)).collect(),
        }
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-12 * (1.0 + b.abs())
    }

    const Z: Vec3 = Vec3::new(0.0, 0.0, 1.0);

    /// A miss is proved only with room to spare, over the interval asked: a line past a
    /// sphere by ten tolerances is a miss, one past it by two is not (its closest approach is
    /// within the reach); a segment that ends before the crossings is a miss, one that reaches
    /// within the reach of them is not; a ruling never is.
    #[test]
    fn a_miss_is_proved_with_room_to_spare_over_the_interval() {
        let ball = Implicit::Sphere {
            centre: v(0.0, 0.0, 0.0),
            radius: 4.0,
        };
        let tol = 1e-6;
        let inf = [f64::NEG_INFINITY, f64::INFINITY];
        assert!(proves_miss(
            &ball,
            v(-9.0, 4.0 + 10.0 * tol, 0.0),
            v(1.0, 0.0, 0.0),
            inf,
            tol
        ));
        assert!(!proves_miss(
            &ball,
            v(-9.0, 4.0 + 2.0 * tol, 0.0),
            v(1.0, 0.0, 0.0),
            inf,
            tol
        ));
        // through the centre: crossings at s = 5 and 13
        assert!(!proves_miss(
            &ball,
            v(-9.0, 0.0, 0.0),
            v(1.0, 0.0, 0.0),
            inf,
            tol
        ));
        assert!(proves_miss(
            &ball,
            v(-9.0, 0.0, 0.0),
            v(1.0, 0.0, 0.0),
            [-3.0, 4.9],
            tol
        ));
        assert!(!proves_miss(
            &ball,
            v(-9.0, 0.0, 0.0),
            v(1.0, 0.0, 0.0),
            [-3.0, 5.0 - tol],
            tol
        ));
        assert!(proves_miss(
            &ball,
            v(-9.0, 0.0, 0.0),
            v(1.0, 0.0, 0.0),
            [5.1, 12.9],
            tol
        ));
        let cyl = Implicit::Cone {
            origin: v(0.0, 0.0, 0.0),
            axis: Z,
            radius: 5.0,
            tan_angle: 0.0,
        };
        assert!(!proves_miss(&cyl, v(5.0, 0.0, -3.0), Z, inf, tol));
        assert!(proves_miss(&cyl, v(3.0, 0.0, -3.0), Z, inf, tol));
    }

    /// The far nappe of a cone is surface too: a line that passes it within the tolerance
    /// touches it (a cone of radius `1 + h / 2` about z, apex at `h = -2`; the far nappe at
    /// `h = -4` has radius 1).
    #[test]
    fn a_near_miss_of_a_cones_far_nappe_touches_it() {
        let cone = Implicit::Cone {
            origin: v(0.0, 0.0, 0.0),
            axis: Z,
            radius: 1.0,
            tan_angle: 0.5,
        };
        assert!(close(whole_distance(&cone, v(1.0, 0.0, -4.0)), 0.0));
        // along y at x = 1 + 1e-9 off the far nappe's circle, h = -4: the near-nappe distance
        // is large, the whole surface's is within the tolerance
        let p = v(1.0 + 1e-9, -5.0, -4.0);
        assert!(cone.distance(v(1.0 + 1e-9, 0.0, -4.0)) > 1.0);
        let m = ss(&line_meets(&cone, p, v(0.0, 1.0, 0.0), 1e-6));
        assert!(!m.is_empty(), "{m:?}");
        assert!(!proves_miss(
            &cone,
            p,
            v(0.0, 1.0, 0.0),
            [f64::NEG_INFINITY, f64::INFINITY],
            1e-6
        ));
    }

    #[test]
    fn a_line_across_a_cylinder_crosses_it_at_its_closed_form_points() {
        let cyl = Implicit::Cone {
            origin: v(1.0, 2.0, 0.0),
            axis: Z,
            radius: 5.0,
            tan_angle: 0.0,
        };
        // along x at y = 2 + 3 from x = -10: crosses at x = 1 -+ 4, s = 7 and 15
        let m = ss(&line_meets(
            &cyl,
            v(-10.0, 5.0, 7.0),
            v(1.0, 0.0, 0.0),
            1e-9,
        ));
        assert_eq!(m.len(), 2);
        assert!(close(m[0].0, 7.0) && close(m[1].0, 15.0), "{m:?}");
        // tangent at y = 2 + 5: one touch at x = 1, s = 11
        let m = ss(&line_meets(
            &cyl,
            v(-10.0, 7.0, 7.0),
            v(1.0, 0.0, 0.0),
            1e-9,
        ));
        assert_eq!(m, vec![(11.0, true)]);
        // a ruling is coincident; a parallel line off it misses
        assert_eq!(
            line_meets(&cyl, v(6.0, 2.0, -3.0), Z, 1e-9),
            LineMeets::Coincident
        );
        assert!(ss(&line_meets(&cyl, v(7.0, 2.0, -3.0), Z, 1e-9)).is_empty());
    }

    #[test]
    fn a_line_through_a_sphere_crosses_it_twice_and_a_tangent_touches_it_once() {
        let sph = Implicit::Sphere {
            centre: v(0.0, 0.0, 0.0),
            radius: 2.0,
        };
        let m = ss(&line_meets(&sph, v(-5.0, 0.0, 0.0), v(1.0, 0.0, 0.0), 1e-9));
        assert!(close(m[0].0, 3.0) && close(m[1].0, 7.0), "{m:?}");
        let m = ss(&line_meets(&sph, v(-5.0, 2.0, 0.0), v(1.0, 0.0, 0.0), 1e-9));
        assert_eq!(m, vec![(5.0, true)]);
        assert!(ss(&line_meets(&sph, v(-5.0, 2.1, 0.0), v(1.0, 0.0, 0.0), 1e-9)).is_empty());
    }

    #[test]
    fn a_cone_line_through_the_apex_crosses_both_nappes() {
        // radius h (45 degrees) about z through the origin; the line x = 1 crosses the cone
        // where |z| = sqrt(1 + y^2): along y = 0, at z = -+1
        let cone = Implicit::Cone {
            origin: v(0.0, 0.0, 0.0),
            axis: Z,
            radius: 0.0,
            tan_angle: 1.0,
        };
        let m = ss(&line_meets(&cone, v(1.0, 0.0, -5.0), Z, 1e-9));
        assert!(close(m[0].0, 4.0) && close(m[1].0, 6.0), "{m:?}");
        // a line through the apex across the axis meets it once, at the apex, as a touch
        let m = ss(&line_meets(
            &cone,
            v(-3.0, 0.0, 0.0),
            v(1.0, 0.0, 0.0),
            1e-9,
        ));
        assert_eq!(m, vec![(3.0, true)]);
    }

    #[test]
    fn a_line_meets_a_torus_in_zero_two_or_four_points() {
        let tor = Implicit::Torus {
            centre: v(0.0, 0.0, 0.0),
            axis: Z,
            major: 3.0,
            minor: 1.0,
        };
        let x = v(1.0, 0.0, 0.0);
        // in the midplane through the centre: x = -+4, -+2 -> s = 1, 3, 7, 9
        let m = ss(&line_meets(&tor, v(-5.0, 0.0, 0.0), x, 1e-9));
        let want = [1.0, 3.0, 7.0, 9.0];
        assert_eq!(m.len(), 4, "{m:?}");
        for (g, w) in m.iter().zip(want) {
            assert!(close(g.0, w) && !g.1, "{m:?}");
        }
        // at height 0.5: the tube's section circle (rho - 3)^2 = 0.75
        let e = 0.75_f64.sqrt();
        let m = ss(&line_meets(&tor, v(-5.0, 0.0, 0.5), x, 1e-9));
        let want = [5.0 - 3.0 - e, 5.0 - 3.0 + e, 5.0 + 3.0 - e, 5.0 + 3.0 + e];
        assert_eq!(m.len(), 4);
        for (g, w) in m.iter().zip(want) {
            assert!(close(g.0, w), "{m:?}");
        }
        // across the ring at y = 3, height 0: rho = sqrt(x^2 + 9) reaches the outer wall
        // rho = 4 at x = -+sqrt(7) and never the inner one: two crossings
        let m = ss(&line_meets(&tor, v(-5.0, 3.0, 0.0), x, 1e-9));
        let r7 = 7.0_f64.sqrt();
        assert_eq!(m.len(), 2, "{m:?}");
        assert!(close(m[0].0, 5.0 - r7) && close(m[1].0, 5.0 + r7), "{m:?}");
        // the axis misses a ring torus; a line over the top at height 1 is tangent to the
        // tube at x = -+3 (s = 2, 8: a double root, met as a touch or as roots there, which
        // the solve's duplicate removal makes one); at height 2 it misses
        assert!(ss(&line_meets(&tor, v(0.0, 0.0, -5.0), Z, 1e-9)).is_empty());
        let m = ss(&line_meets(&tor, v(-5.0, 0.0, 1.0), x, 1e-9));
        assert!(!m.is_empty(), "{m:?}");
        assert!(
            m.iter()
                .all(|g| (g.0 - 2.0).abs() < 1e-4 || (g.0 - 8.0).abs() < 1e-4),
            "{m:?}"
        );
        assert!(
            m.iter().any(|g| (g.0 - 2.0).abs() < 1e-4)
                && m.iter().any(|g| (g.0 - 8.0).abs() < 1e-4)
        );
        assert!(ss(&line_meets(&tor, v(-5.0, 0.0, 2.0), x, 1e-9)).is_empty());
        // the line y = 2 in the midplane is tangent to the inner wall at x = 0 (s = 5) and
        // crosses the outer wall at x = -+sqrt(12)
        let m = ss(&line_meets(&tor, v(-5.0, 2.0, 0.0), x, 1e-9));
        let r12 = 12.0_f64.sqrt();
        assert!(
            close(m[0].0, 5.0 - r12) && close(m[m.len() - 1].0, 5.0 + r12),
            "{m:?}"
        );
        assert!(
            m[1..m.len() - 1].iter().all(|g| (g.0 - 5.0).abs() < 1e-4) && m.len() >= 3,
            "{m:?}"
        );
        // a near miss: the line over the top at height 1 + 5e-10 passes within 1e-9: touches
        let m = ss(&line_meets(&tor, v(-5.0, 0.0, 1.0 + 5e-10), x, 1e-9));
        assert_eq!(m.len(), 2, "{m:?}");
        assert!(m.iter().all(|g| g.1), "{m:?}");
        assert!(
            (m[0].0 - 2.0).abs() < 1e-4 && (m[1].0 - 8.0).abs() < 1e-4,
            "{m:?}"
        );
    }
}
