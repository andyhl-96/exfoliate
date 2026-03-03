import jax
import jax.numpy as jnp

@jax.jit
def sphere(q):
    # pos = robot.forward_kinematics(q)[-1, 4:]
    return jnp.array((q[0])**2 + (q[1])**2 + (q[2])**2 -
                     0.5**2)

@jax.jit
def ellipsoid(q):
    # pos = robot.forward_kinematics(q)[-1, 4:]
    return jnp.array((q[0] / 0.5)**2 + (q[1] / 0.25)**2 + (q[2] / 0.25)**2 -
                     1)