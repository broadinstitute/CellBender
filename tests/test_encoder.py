"""Test the encoders."""

import numpy as np
import pyro
import torch

from cellbender.remove_background.vae.encoder import CompositeEncoder, EncodeNonZLatents, EncodeZ


def test_minibatch_of_one_cell():
    """The last minibatch of the posterior can have a single cell."""
    pyro.clear_param_store()
    pyro.set_rng_seed(0)
    pyro.param("d_empty_loc", torch.tensor(4.0))
    encoder = CompositeEncoder(
        {
            "z": EncodeZ(input_dim=50, hidden_dims=[16], output_dim=4, input_transform="normalize"),
            "other": EncodeNonZLatents(
                n_genes=50,
                z_dim=4,
                log_count_crossover=np.log(250),
                prior_log_cell_counts=np.log(1000),
                empty_log_count_threshold=np.log(80),
                prior_logit_cell_prob=0.0,
                input_transform="normalize",
            ),
        }
    )

    def encode(x):
        encoded = encoder(x=x, chi_ambient=torch.full((50,), 1 / 50), cell_prior_log=torch.tensor(1000.0).log())
        return [*encoded.pop("z").values(), *encoded.values()]

    x = torch.poisson(torch.full((20, 50), 20.0))
    encode(x)
    encoder["z"].eval()
    encoder["other"].eval()
    for one, all_cells in zip(encode(x[:1]), encode(x), strict=True):
        torch.testing.assert_close(one, all_cells[:1], rtol=1e-4, atol=1e-4)
