from base import Net
from worddata import *
import sys


def neutral(net):
    # No question or solved instance, only the fixed answer prefix.
    return net.body(net.encode([prompt("")]))[0, -1].float()


if __name__ == "__main__":
    for k in sys.argv[1:]:
        net = Net(k)
        np.save("word/" + k + "-neutral.npy", neutral(net).numpy())
        del net
