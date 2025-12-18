import transforms3d
import numpy as np

# x,y,z - np.pi/3, np.pi/6, np.pi/4
# y,pi/2-x,pi/2-z
quaternion = transforms3d.euler.euler2quat(np.pi/3, np.pi/6, np.pi/4,axes='rxyz')
# eular2quat: [ 0.61237244  0.35355339  0.61237244 -0.35355339]
print("eular2quat:", quaternion)

eular = transforms3d.euler.quat2euler(np.array([0.723, 0.532, 0.022, 0.440]),axes='rxyz')
print("quat2euler:", eular)
a= [12 * 1.068855633247797/np.pi, 12 * -0.45161494222099047/np.pi, 12 * 0.8231198653590013/np.pi]
print("a:", a)
# modify the quaternion = transforms3d.euler.euler2quat(np.pi/3, np.pi/2, 0)?


