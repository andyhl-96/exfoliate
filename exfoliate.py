import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from functools import partial
import time
from constraints import *

@jax.jit
def niederreiter(N):
    primes = jnp.array([
        2,
        3,
        5,
        7,
        11,
        13,
        17,
        19,
        23,
        29,
        31,
        37,
        41,
        43,
        47,
        53
        ]
    )
    indices = jnp.arange(1, 1000001, 1)
    return jnp.mod(indices[:, None] * jnp.sin(2 * jnp.pi * (1 / jnp.sqrt(primes)) + 1 / jnp.cbrt(primes)), 1)

def generate_samples(dim: int, num: int):
    samples = niederreiter(num)
    return samples[0:num, 0:dim]

@jax.jit
def scale_points(X, low, high):
    return low + (high - low) * X

@partial(jax.jit, static_argnames=['f'])
def jcd_jit(f, x):
    J = jax.grad(f)
    # J_dag = jnp.linalg.pinv(jnp.array([J(qk)]))
    J_dag = jnp.transpose(jnp.array([J(x)]))
    d = jnp.array([-f(x)])
    dx = J_dag @ d
    return x + dx

@partial(jax.jit, static_argnames=['f'])
def jcd(f, X):
    proj = jax.vmap(jcd_jit, in_axes=(None, 0))
    return proj(f, X)

@jax.jit
def knn(x, X):
    diff = X - x
    dists = jnp.linalg.norm(diff, axis = 1)
    inds = jnp.argsort(dists)
    return inds

# force on x0 from x1
@jax.jit
def Ograv_jit(x0, x1):
    G = 0.2
    r = jnp.linalg.norm(x0 - x1)
    F = (x0 - x1) / r * G / (r ** 2)
    return F

@partial(jax.jit, static_argnames=['f'])
def Ograv_batch(f, x, X):
    n = X.shape[0]
    g = jax.grad(f)(x)
    Ograv_batch = jax.vmap(Ograv_jit, in_axes = (None, 0))
    forces = Ograv_batch(x, X)
    forces = jnp.nansum(forces, axis = 0)
    proj = jnp.dot(forces, g) / jnp.dot(g, g) * g
    forces -= proj
    forces = jnp.log(n) * forces / n ** 2
    return forces

@partial(jax.jit, static_argnames=['f'])
def Ograv(f, X):
    Ograv_all = jax.vmap(Ograv_batch, in_axes = (None, 0, None))
    forces = Ograv_all(f, X, X)
    return X + forces

f = sphere

# compile
samples = generate_samples(3, 1000)
samples = scale_points(samples, -1, 1)

ts = time.perf_counter()
samples = generate_samples(3, 1000)
samples = scale_points(samples, -1, 1)
tf = time.perf_counter()
print(f"sample time: {tf - ts}")

jcd(f, samples)
Ograv(f, samples)

ts = time.perf_counter()
Ograv(f, samples)
tf = time.perf_counter()
print(f"ograv: {tf - ts}")

ts = time.perf_counter()
jcd(f, samples)
tf = time.perf_counter()
print(f"jcd: {tf - ts}")
knn(samples[0], samples)
ts = time.perf_counter()
inds = knn(samples[0], samples)
tf = time.perf_counter()
print(f"knn: {tf - ts}")
# print(inds)
x = samples
ts = time.perf_counter()
for i in range(10):
    x = jcd(f, x)
for i in range(5):
    for j in range(50):
        x = Ograv(f, x)
    for j in range(5):
        x = jcd(f, x)
tf = time.perf_counter()
print(f"project time: {tf - ts}")
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(x[:, 0], x[:, 1], x[:, 2])
ax.set_aspect('equal')
# plt.show()
plt.savefig("test.png")