import open3d as o3d

# Load the mesh
mesh = o3d.io.read_triangle_mesh('/home/sulab/Haoyang/gen_grasp/gen_grasp/assets/data/mani_skill2_ycb/models/003_cracker_box/collision.obj.coacd.ply')

# Convert mesh to point cloud
point_cloud = mesh.sample_points_poisson_disk(number_of_points=1000)

# Visualize the point cloud
o3d.visualization.draw_geometries([point_cloud])
