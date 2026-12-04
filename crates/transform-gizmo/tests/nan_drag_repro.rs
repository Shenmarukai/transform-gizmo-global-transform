//! Deterministic reproduction of the NaN tessellation panic seen when a
//! rotation gizmo drag starts in Local orientation (the app died with
//! "Comparing NaN vectors" in epaint's tessellator on the first active frame).
//!
//! The test drives the gizmo core exactly like the bevy layer does:
//! hover -> press -> arc-drag -> release, checking every frame's result
//! transforms AND the generated draw vertices for non-finite values.

use transform_gizmo::{
    config::{ GizmoConfig, GizmoMode, GizmoOrientation, TransformPivotPoint },
    gizmo::GizmoInteraction,
    math::{ Pos2, Rect, Transform },
    Gizmo,
};

fn perspective( fov_y: f64, aspect: f64, near: f64, far: f64 ) -> [f64; 16] {
    let f = 1.0 / ( fov_y / 2.0 ).tan();
    [
        f / aspect, 0.0, 0.0, 0.0,
        0.0, f, 0.0, 0.0,
        0.0, 0.0, ( far + near ) / ( near - far ), -1.0,
        0.0, 0.0, ( 2.0 * far * near ) / ( near - far ), 0.0,
    ]
}

fn look_at( eye: [f64; 3], at: [f64; 3] ) -> [f64; 16] {
    // Straightforward right-handed look-at.
    let up = [ 0.0, 1.0, 0.0 ];
    let f = {
        let d = [ at[0] - eye[0], at[1] - eye[1], at[2] - eye[2] ];
        let l = ( d[0] * d[0] + d[1] * d[1] + d[2] * d[2] ).sqrt();
        [ d[0] / l, d[1] / l, d[2] / l ]
    };
    let r = {
        let c = [
            up[1] * f[2] - up[2] * f[1],
            up[2] * f[0] - up[0] * f[2],
            up[0] * f[1] - up[1] * f[0],
        ];
        let l = ( c[0] * c[0] + c[1] * c[1] + c[2] * c[2] ).sqrt();
        [ c[0] / l, c[1] / l, c[2] / l ]
    };
    let u = [
        f[1] * r[2] - f[2] * r[1],
        f[2] * r[0] - f[0] * r[2],
        f[0] * r[1] - f[1] * r[0],
    ];
    // Column-major view matrix (glam convention used by the gizmo core).
    [
        r[0], u[0], -f[0], 0.0,
        r[1], u[1], -f[1], 0.0,
        r[2], u[2], -f[2], 0.0,
        -( r[0] * eye[0] + r[1] * eye[1] + r[2] * eye[2] ),
        -( u[0] * eye[0] + u[1] * eye[1] + u[2] * eye[2] ),
        f[0] * eye[0] + f[1] * eye[1] + f[2] * eye[2],
        1.0,
    ]
}

fn matrix_from( cols: &[f64; 16] ) -> mint::RowMatrix4<f64> {
    // glam DMat4::from_cols_array is column-major; mint::RowMatrix4 wants
    // rows. Transpose.
    let mut rows = [ 0.0; 16 ];
    for c in 0..4 {
        for r in 0..4 {
            rows[ r * 4 + c ] = cols[ c * 4 + r ];
        }
    }
    mint::RowMatrix4::<f64>::from(rows)
}

fn config_for( view: mint::RowMatrix4<f64>, proj: mint::RowMatrix4<f64> ) -> GizmoConfig {
    GizmoConfig {
        view_matrix: view,
        projection_matrix: proj,
        viewport: Rect::from_min_max( Pos2::new( 0.0, 0.0 ), Pos2::new( 751.0, 2130.0 ) ),
        modes: GizmoMode::all_rotate() | GizmoMode::all_translate() | GizmoMode::all_scale(),
        mode_override: None,
        orientation: GizmoOrientation::Local,
        pivot_point: TransformPivotPoint::MedianPoint,
        snapping: false,
        snap_angle: 15.0_f32.to_radians(),
        snap_distance: 0.5,
        snap_scale: 0.1,
        visuals: Default::default(),
        pixels_per_point: 1.0,
    }
}

/// Simulates a full hover-press-drag-release interaction at `grab` (screen
/// pos where the press happens), sweeping the cursor by `dx`/`dy` per frame
/// for `frames` frames, and asserts every intermediate result and draw vertex
/// stays finite. Returns a description of the first non-finite value found.
fn simulate_drag( config: GizmoConfig, target: Transform, grab: (f32, f32), dx: f32, dy: f32, frames: usize ) -> Result<(), String> {
    let mut gizmo = Gizmo::new( config );
    let targets = [ target ];

    // Idle frame to sync config with the target.
    let _ = gizmo.update(
        GizmoInteraction { cursor_pos: grab, hovered: false, drag_started: false, dragging: false },
        &targets,
    );

    // Hover directly at the grab point.
    let _ = gizmo.update(
        GizmoInteraction { cursor_pos: grab, hovered: true, drag_started: false, dragging: false },
        &targets,
    );

    // Press.
    let _ = gizmo.update(
        GizmoInteraction { cursor_pos: grab, hovered: true, drag_started: true, dragging: true },
        &targets,
    );

    let mut cursor = grab;
    for frame in 0..frames {
        cursor.0 += dx;
        cursor.1 += dy;
        let result = gizmo.update(
            GizmoInteraction { cursor_pos: cursor, hovered: true, drag_started: false, dragging: true },
            &targets,
        );

        if let Some( ( _res, updated ) ) = &result {
            for ( i, t ) in updated.iter().enumerate() {
                if !t.translation.x.is_finite() || !t.translation.y.is_finite() || !t.translation.z.is_finite() {
                    return Err( format!( "frame {frame}: target {i} translation {:?}", t.translation ) );
                }
                let q = t.rotation;
                if !q.v.x.is_finite() || !q.v.y.is_finite() || !q.v.z.is_finite() || !q.s.is_finite() {
                    return Err( format!( "frame {frame}: target {i} rotation {:?}", q ) );
                }
            }
        }

        let draw = gizmo.draw();
        for ( i, v ) in draw.vertices.iter().enumerate() {
            if !v[0].is_finite() || !v[1].is_finite() {
                return Err( format!( "frame {frame}: draw vertex {i} = {v:?} (cursor at {cursor:?})" ) );
            }
        }
    }

    // Release.
    let _ = gizmo.update(
        GizmoInteraction { cursor_pos: cursor, hovered: true, drag_started: false, dragging: false },
        &targets,
    );

    Ok(())
}

fn axis_quat( axis: [f64; 3], deg: f64 ) -> mint::Quaternion<f64> {
    let half = deg.to_radians() / 2.0;
    let l = ( axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2] ).sqrt();
    let s = half.sin();
    mint::Quaternion::<f64>::from([ axis[0] / l * s, axis[1] / l * s, axis[2] / l * s, half.cos() ])
}

fn quat_mul( a: &mint::Quaternion<f64>, b: &mint::Quaternion<f64> ) -> mint::Quaternion<f64> {
    // glam convention: (v, s); q = a * b
    let av = [ a.v.x, a.v.y, a.v.z ];
    let bv = [ b.v.x, b.v.y, b.v.z ];
    let cross = [
        av[1] * bv[2] - av[2] * bv[1],
        av[2] * bv[0] - av[0] * bv[2],
        av[0] * bv[1] - av[1] * bv[0],
    ];
    mint::Quaternion::<f64>::from([
        a.s * bv[0] + b.s * av[0] + cross[0],
        a.s * bv[1] + b.s * av[1] + cross[1],
        a.s * bv[2] + b.s * av[2] + cross[2],
        a.s * b.s - ( av[0] * bv[0] + av[1] * bv[1] + av[2] * bv[2] ),
    ])
}

#[test]
fn rotation_drag_local_orientation_stays_finite() {
    let proj = || matrix_from( &perspective( 45.0_f64.to_radians(), 751.0 / 2130.0, 0.1, 5000.0 ) );

    // Sweep the target orientation: identity, the tilt arm's rest pitch
    // (R_x(90deg)), pan extremes (R_y(+-90deg)), combined orientations, and
    // a few arbitrary ones the mangled rig can end up in.
    let rotations: Vec<(String, mint::Quaternion<f64>)> = vec![
        ( "identity".into(), mint::Quaternion::<f64>::from([ 0.0, 0.0, 0.0, 1.0 ]) ),
        ( "pitch90".into(), axis_quat( [ 1.0, 0.0, 0.0 ], 90.0 ) ),
        ( "pitch120".into(), axis_quat( [ 1.0, 0.0, 0.0 ], 120.0 ) ),
        ( "yaw90".into(), axis_quat( [ 0.0, 1.0, 0.0 ], 90.0 ) ),
        ( "yaw-90".into(), axis_quat( [ 0.0, 1.0, 0.0 ], -90.0 ) ),
        ( "yaw90_pitch90".into(), quat_mul( &axis_quat( [ 0.0, 1.0, 0.0 ], 90.0 ), &axis_quat( [ 1.0, 0.0, 0.0 ], 90.0 ) ) ),
        ( "roll180".into(), axis_quat( [ 0.0, 0.0, 1.0 ], 180.0 ) ),
        ( "arbitrary".into(), axis_quat( [ 0.3, -0.5, 0.81 ], 137.0 ) ),
    ];

    // Sweep the target scale too: a scale drag through zero on a free
    // entity leaves a degenerate scale, which collapses all ring geometry
    // into a single point and NaNs the tessellator.
    let scales: Vec<(String, [f64; 3])> = vec![
        ( "one".into(), [ 1.0, 1.0, 1.0 ] ),
        ( "zero".into(), [ 0.0, 0.0, 0.0 ] ),
        ( "negative".into(), [ -1.0, -1.0, -1.0 ] ),
        ( "mixed_zero".into(), [ 1.0, 0.0, 1.0 ] ),
        ( "tiny".into(), [ 1e-9, 1e-9, 1e-9 ] ),
    ];

    let center = ( 375.0_f32, 1100.0_f32 );
    let radius = 90.0_f32;

    // Edge-on cameras: looking ALONG each axis so some ring's visible arc
    // shrinks to ~zero (arc_angle -> 0). steps() then returns 1 and
    // step_size = angle / (step_count - 1) divides by zero -> NaN points.
    let views: Vec<(String, [f64; 16])> = vec![
        ( "diagonal".into(), look_at( [ 0.0, 300.0, 600.0 ], [ 0.0, 100.0, 0.0 ] ) ),
        ( "along_x".into(), look_at( [ 600.0, 105.0, 0.0 ], [ 0.0, 105.0, 0.0 ] ) ),
        ( "along_z".into(), look_at( [ 0.0, 105.0, 600.0 ], [ 0.0, 105.0, 0.0 ] ) ),
        ( "along_y".into(), look_at( [ 0.0, 600.0, 0.001 ], [ 0.0, 105.0, 0.0 ] ) ),
        ( "along_neg_x".into(), look_at( [ -600.0, 105.0, 0.0 ], [ 0.0, 105.0, 0.0 ] ) ),
    ];

    let mut failures = Vec::new();
    for ( view_name, view_cols ) in &views {
        for ( name, rot ) in &rotations {
            for ( scale_name, scale ) in &scales {
                let target = Transform {
                    translation: [ 0.0, 105.0, 0.0 ].into(),
                    rotation: *rot,
                    scale: (*scale).into(),
                };
                // Grab points swept finely around the ring so some land on
                // sub-pixel or degenerate arcs.
                for step in 0..24 {
                    let ang = step as f32 * std::f32::consts::FRAC_PI_2 / 6.0;
                    let grab = ( center.0 + radius * ang.cos(), center.1 + radius * ang.sin() );
                    for ( dx, dy ) in [ ( 6.0_f32, -4.0_f32 ), ( -6.0_f32, 4.0_f32 ), ( 4.0_f32, 6.0_f32 ), ( -4.0_f32, -6.0_f32 ) ] {
                        let cfg = config_for( matrix_from( view_cols ), proj() );
                        if let Err( e ) = simulate_drag( cfg, target, grab, dx, dy, 40 ) {
                            failures.push( format!( "view={view_name} rot={name} scale={scale_name} grab ({:.0},{:.0}) d=({},{}) -> {}", grab.0, grab.1, dx, dy, e ) );
                            if failures.len() > 8 { break; }
                        }
                    }
                    if failures.len() > 8 { break; }
                }
            }
            if failures.len() > 8 { break; }
        }
        if failures.len() > 8 { break; }
    }

    assert!( failures.is_empty(), "non-finite values found:\n{}", failures.join( "\n" ) );
}
