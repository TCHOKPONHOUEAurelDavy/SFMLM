import open3d as o3d

cloud = o3d.io.read_point_cloud(
    "rreconstruction/larabanga_all_51_fast3r_mps.ply"
)

print(cloud)
o3d.visualization.draw_geometries(
    [cloud],
    window_name="Larabanga Mosque Reconstruction",
    width=1280,
    height=800,
)