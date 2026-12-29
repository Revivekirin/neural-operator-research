"""Batch the official per-pixel random draws. Test pixels and RNG state before use."""
import numpy as np
from numba import njit
from skimage.filters import gaussian


@njit(cache=True)
def shuffle(x,d,draws):
    # Original NumPy tuple assignment aliases the first pixel at the second store.
    for i in range(len(draws)):
        for h in range(x.shape[0]-d,d,-1):
            for w in range(x.shape[1]-d,d,-1):
                dx,dy=draws[i,x.shape[0]-d-h,x.shape[1]-d-w]
                for c in range(3):
                    x[h,w,c]=x[h+dy,w+dx,c]


def glass(x,severity=1):
    sigma,d,n=[(.5,1,3),(.7,1,3),(.9,2,3),(1.,2,2),(1.1,3,2),(1.3,3,2),(1.5,4,2),(1.8,4,2),(2.2,5,1),(2.5,5,1)][severity-1]
    x=np.uint8(gaussian(np.array(x)/255.,sigma=sigma,channel_axis=-1)*255)
    draws=np.random.randint(-d,d,size=(n,x.shape[0]-2*d,x.shape[1]-2*d,2))
    shuffle(x,d,draws)
    return np.clip(gaussian(x/255.,sigma=sigma,channel_axis=-1),0,1)*255


def install():
    import libero.libero.envs.env_wrapper as wrapper
    img=np.random.default_rng(4).integers(0,256,size=(64,64,3),dtype=np.uint8)
    for level in (4,6,7):
        np.random.seed(82)
        ref=wrapper.glass_blur(img,level)
        state=np.random.get_state()
        np.random.seed(82)
        np.testing.assert_array_equal(glass(img,level),ref)
        for a,b in zip(np.random.get_state(),state):
            np.testing.assert_array_equal(a,b)
    wrapper.glass_blur=glass
