using Distributions: Poisson

# A seasonal bump of known timing whose amplitude is the slow static: the data say nothing about
# it between bumps. The innovation scale of the level is the fast static, visible every day.
const PERIOD = 30
bump(t) = exp(-0.5 * ((mod(t, PERIOD) - PERIOD / 2) / 3.0)^2)

function bump_model(; amp_prior = positive_gaussian(:amp, 0.5, 0.4))
    sigma_prior = positive_gaussian(:sigma_level, 0.05, 0.04)
    spec = RWParamSpec(:level; init = positive_gaussian(:level, 1.0, 0.2), sigma_rate = HyperParam(sigma_prior))
    layout = StateLayout((:X,), (:reports,), (:level,))
    stochastic = build_stochastic_update(layout, (spec,))
    vf!(du, u, p, t) = begin
        hyper, latent = p
        du[:X] = 0.0
        du[:reports] = hyper.scale * exp(hyper.amp * bump(t)) * latent.level
        nothing
    end
    return EpiModel(;
        vectorfield! = vf!, layout, stochastic,
        observation = (SignalObservationSpec(1, PoissonNoise(); name = :reports),),
        hyperparams = (scale = 100.0, amp = 0.5, sigma_level = 0.05),
        priors = (amp = amp_prior, sigma_level = sigma_prior),
        initial_state = [1.0, 100.0, stochastic.to_unconstrained((level = 1.0,))[1]],
    )
end

function bump_data(rng, n; amplitude = 1.0)
    x = 0.0
    return Union{Missing, Float64}[
        (x = 0.98 * x + 0.02 * randn(rng); Float64(rand(rng, Poisson(100.0 * exp(amplitude * bump(t - 0.5) + x)))))
            for t in 1:n
    ]
end
