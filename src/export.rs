use std::path::Path;

use anyhow::{Context, Result, bail};
use glam::{DMat4, DVec4};
use openusd::gf::{Mat4d, Vec3f};
use openusd::tf::Token;
use openusd::usd;
use openusd::vt::Value;

use crate::{AnnyOutput, AnnyReference};

impl AnnyReference {
    /// Export an evaluated `AnnyOutput` (native quads + 163-bone `UsdSkel` rig) to binary `.usdc`.
    pub fn export_usdc(&self, output: &AnnyOutput, path: impl AsRef<Path>) -> Result<()> {
        let meta = &self.bundle.metadata;
        let static_data = &self.bundle.static_data;

        let quads = &static_data.faces_quads;
        if quads.shape.len() != 2 || quads.shape[1] != 4 {
            bail!("expected faces_quads with shape [N, 4], got {:?}", quads.shape);
        }

        let verts = &output.posed_vertices;
        if verts.shape.len() != 3 || verts.shape[2] != 3 {
            bail!("expected posed_vertices with shape [B, V, 3], got {:?}", verts.shape);
        }

        let v_count = verts.shape[1];
        let q_count = quads.shape[0];
        let b_count = meta.bone_labels.len();

        // 1. Points (Vec3f[])
        let points: Vec<Vec3f> = verts.data[..v_count * 3]
            .chunks_exact(3)
            .map(|xyz| Vec3f {
                x: xyz[0] as f32,
                y: xyz[1] as f32,
                z: xyz[2] as f32,
            })
            .collect();

        // 2. Native quad topology
        let face_vertex_counts: Vec<i32> = vec![4; q_count];
        let face_vertex_indices: Vec<i32> = quads.data.iter().map(|&idx| idx as i32).collect();

        // 3. Per-vertex skinning influences
        let influences_per_vertex = static_data.vertex_bone_indices.shape[1];
        let joint_indices: Vec<i32> = static_data.vertex_bone_indices.data
            [..v_count * influences_per_vertex]
            .iter()
            .map(|&idx| idx as i32)
            .collect();
        let joint_weights: Vec<f32> = static_data.vertex_bone_weights.data
            [..v_count * influences_per_vertex]
            .iter()
            .map(|&w| w as f32)
            .collect();

        // 4. Hierarchical UsdSkel joint paths (e.g., "root/pelvis/spine01")
        let joints: Vec<Token> = (0..b_count)
            .map(|i| Token::from(build_joint_path(i, &meta.bone_labels, &meta.bone_parents)))
            .collect();

        // 5. Bind & rest transforms (convert Anny row-major 4x4 to USD row-vector Mat4d)
        let mut world_mats = Vec::with_capacity(b_count);
        for m in output.rest_bone_poses.data[..b_count * 16].chunks_exact(16) {
            world_mats.push(row_major_to_dmat4(m));
        }

        let mut bind_transforms = Vec::with_capacity(b_count);
        let mut rest_transforms = Vec::with_capacity(b_count);
        for i in 0..b_count {
            let world = world_mats[i];
            bind_transforms.push(dmat4_to_usd_mat4d(&world));

            let parent = meta.bone_parents[i];
            let local = if parent >= 0 && (parent as usize) < b_count {
                world_mats[parent as usize].inverse() * world
            } else {
                world
            };
            rest_transforms.push(dmat4_to_usd_mat4d(&local));
        }

        // 6. Author in-memory USD Stage
        let stage = usd::Stage::builder()
            .in_memory("anny_export.usdc")
            .map_err(|e| anyhow::anyhow!("failed to create USD stage: {e}"))?;

        stage
            .set_default_prim("Anny")
            .map_err(|e| anyhow::anyhow!("failed to set defaultPrim: {e}"))?;
        stage
            .set_stage_metadata("upAxis", Value::Token(Token::from("Z")))
            .map_err(|e| anyhow::anyhow!("failed to set upAxis: {e}"))?;
        stage
            .set_stage_metadata("metersPerUnit", Value::Double(1.0))
            .map_err(|e| anyhow::anyhow!("failed to set metersPerUnit: {e}"))?;

        // SkelRoot
        stage
            .define_typed_prim("/Anny", "SkelRoot")
            .map_err(|e| anyhow::anyhow!("failed to define SkelRoot: {e}"))?;

        // Quad Mesh with SkelBindingAPI
        let mesh_prim = stage
            .define_typed_prim("/Anny/Mesh", "Mesh")
            .map_err(|e| anyhow::anyhow!("failed to define Mesh: {e}"))?;
        mesh_prim
            .add_applied_schema("SkelBindingAPI")
            .map_err(|e| anyhow::anyhow!("failed to apply SkelBindingAPI: {e}"))?;

        stage
            .create_attribute("/Anny/Mesh.points", "point3f[]")?
            .set(points)?;
        stage
            .create_attribute("/Anny/Mesh.faceVertexCounts", "int[]")?
            .set(face_vertex_counts)?;
        stage
            .create_attribute("/Anny/Mesh.faceVertexIndices", "int[]")?
            .set(face_vertex_indices)?;
        stage
            .create_attribute("/Anny/Mesh.subdivisionScheme", "token")?
            .set(Token::from("none"))?;

        stage
            .create_attribute("/Anny/Mesh.primvars:skel:jointIndices", "int[]")?
            .set(joint_indices)?
            .set_metadata("interpolation", Value::Token(Token::from("vertex")))?
            .set_metadata(
                "elementSize",
                Value::Int(influences_per_vertex as i32),
            )?;

        stage
            .create_attribute("/Anny/Mesh.primvars:skel:jointWeights", "float[]")?
            .set(joint_weights)?
            .set_metadata("interpolation", Value::Token(Token::from("vertex")))?
            .set_metadata(
                "elementSize",
                Value::Int(influences_per_vertex as i32),
            )?;

        stage
            .create_relationship("/Anny/Mesh.skel:skeleton")?
            .add_target("/Anny/Skeleton")?;

        // Skeleton
        stage
            .define_typed_prim("/Anny/Skeleton", "Skeleton")
            .map_err(|e| anyhow::anyhow!("failed to define Skeleton: {e}"))?;

        stage
            .create_attribute("/Anny/Skeleton.joints", "token[]")?
            .set(joints)?;
        stage
            .create_attribute("/Anny/Skeleton.bindTransforms", "matrix4d[]")?
            .set(bind_transforms)?;
        stage
            .create_attribute("/Anny/Skeleton.restTransforms", "matrix4d[]")?
            .set(rest_transforms)?;

        // 7. Export root layer atomically to binary .usdc
        let path_str = path
            .as_ref()
            .to_str()
            .context("output path is not valid UTF-8")?;
        stage
            .root_layer()
            .export(path_str)
            .map_err(|e| anyhow::anyhow!("failed to export {path_str}: {e}"))?;

        Ok(())
    }
}

fn sanitize_usd_token(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for (i, ch) in name.chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if i == 0 && ch.is_ascii_digit() {
                out.push('_');
            }
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() { "_bone".into() } else { out }
}

fn build_joint_path(idx: usize, labels: &[String], parents: &[i64]) -> String {
    let mut chain = Vec::new();
    let mut cur = idx as i64;
    let mut guard = 0;
    while cur >= 0 && (cur as usize) < labels.len() && guard < labels.len() {
        chain.push(sanitize_usd_token(&labels[cur as usize]));
        cur = parents[cur as usize];
        guard += 1;
    }
    chain.reverse();
    chain.join("/")
}

fn row_major_to_dmat4(m: &[f64]) -> DMat4 {
    DMat4::from_cols(
        DVec4::new(m[0], m[4], m[8], m[12]),
        DVec4::new(m[1], m[5], m[9], m[13]),
        DVec4::new(m[2], m[6], m[10], m[14]),
        DVec4::new(m[3], m[7], m[11], m[15]),
    )
}

fn dmat4_to_usd_mat4d(m: &DMat4) -> Mat4d {
    Mat4d(m.to_cols_array())
}

