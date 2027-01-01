# Figures of the documentation, computed with the package at build time and saved as SVG in src/assets/figures, in a
# light and a dark variant: the stylesheet assets/figures.css shows the one of the theme of the reader.
using Plots
# GR draws without a display on the CI runner
ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")
gr()

const FIGURES = mkpath(joinpath(@__DIR__, "src", "assets", "figures"))

# The palette of the figures, in the order of its use: blue, teal, amber; `quiet` for the marks that are context. The diverging
# pair is blue below zero and amber above. The light variants are darker steps of the same hues.
const THEMES = (light = (series = ["#2563d9", "#0a8a6f", "#b86e0b"], quiet = "#a7adb8", ring = "#ffffff", text = "#1f2328", muted = "#5b6470", axis = "#b9b4ab", grid = "#e6e3de", floor = "#f3f1ec", mesh = ["#dfe5f0", "#8fa9d6"], diverging = ["#2563d9", "#f1efeb", "#c47a12"], ramp = ["#9db8ec", "#2563d9", "#12306b"]), dark = (series = ["#4f8cff", "#00d4aa", "#ffb84d"], quiet = "#5a6684", ring = "#0b1020", text = "#f5f7fa", muted = "#a0aec0", axis = "#3a4466", grid = "#252d47", floor = "#151b2e", mesh = ["#1b2442", "#3d5596"], diverging = ["#4f8cff", "#1d2540", "#ffb84d"], ramp = ["#c3d6ff", "#4f8cff", "#2b4a8c"]))
# The second encoding of the series, for a reader who does not see the colours
const MARKERS = [:circle, :rect, :utriangle]

# 760 points wide, the column of the text: on a phone a figure scrolls inside its frame instead of getting too small to read (site.css)
function base_plot(theme; kwargs...)
    return plot(; size = (760, 430), background_color = :transparent, foreground_color_text = theme.muted, foreground_color_guide = theme.muted, foreground_color_axis = theme.axis, foreground_color_border = theme.axis, foreground_color_legend = nothing, legend_background_color = :transparent, legendfontcolor = theme.text, titlefontcolor = theme.text, gridcolor = theme.grid, gridalpha = 1, gridlinewidth = 1, framestyle = :axes, fontfamily = "sans-serif", titlefontsize = 11, guidefontsize = 10, tickfontsize = 9, legendfontsize = 10, titlelocation = :left, left_margin = 3Plots.mm, bottom_margin = 3Plots.mm, kwargs...)
end

function save_themes(draw, name)
    for (theme_name, theme) in pairs(THEMES)
        savefig(draw(theme), joinpath(FIGURES, "$name-$theme_name.svg"))
    end
end

# The @example blocks of a page, run in a module of their own up to the one that defines `last_name`, so that a figure
# shows the data of the page without a copy of its code. The bindings are newer than this function: they are read in
# the latest world.
function page_module(page_name, block_name, last_name)
    page = read(joinpath(@__DIR__, "src", page_name), String)
    # not the name of the block alone: a page may give it to a variable, and a module has its own name as a constant
    example = Module(Symbol(block_name, :_page))
    for block in eachmatch(Regex("```@example $block_name\\r?\\n(.*?)```", "s"), page)
        Base.include_string(example, block.captures[1])
        Base.invokelatest(isdefined, example, last_name) && break
    end
    return example
end
"The variables `names` of a page, as a named tuple."
from_page(page, names...) = Base.invokelatest(() -> NamedTuple{names}(map(name -> getfield(page, name), names)))

# The picture of the home page, an SVG written by hand: the paths of the @example block of index.md. Those that touch the barrier stop
# there, with a dot; of the others, those that end above the strike are blue.
using FinancialMonteCarlo, Printf, TOML
using FinancialToolbox: blsimpv

function hero_svg(theme, (; paths, option))
    W, H, left, right, top, bottom = 960, 720, 76, 880, 30, 640
    low, high = 75.0, 155.0
    steps = size(paths, 2) - 1
    X(j) = muladd(right - left, (j - 1) / steps, left)
    Y(s) = clamp(muladd(bottom - top, (high - s) / (high - low), top), top, bottom)
    D, K = option.barrier, option.K
    below, _, above = theme.diverging
    lines, dots = String[], String[]
    for path in eachrow(paths)
        hit = findfirst(<(D), path)
        stop = something(hit, steps + 1)
        colour, rank, opacity, width = hit !== nothing ? (above, 2, 0.55, 1.3) : last(path) > K ? (below, 3, 0.75, 1.5) : (theme.quiet, 1, 0.9, 1.2)
        points = join((@sprintf("%.1f,%.1f", X(j), Y(path[j])) for j = 1:stop), " ")
        push!(lines, "$rank<polyline points=\"$points\" fill=\"none\" stroke=\"$colour\" stroke-width=\"$width\" stroke-opacity=\"$opacity\" stroke-linejoin=\"round\"/>")
        hit === nothing ? last(path) > K && push!(dots, @sprintf("<circle cx=\"%.1f\" cy=\"%.1f\" r=\"5\" fill=\"%s\" stroke=\"%s\" stroke-width=\"1.5\"/>", X(stop), Y(path[stop]), below, theme.ring)) : push!(dots, @sprintf("<circle cx=\"%.1f\" cy=\"%.1f\" r=\"6\" fill=\"%s\" stroke=\"%s\" stroke-width=\"1.5\"/>", X(stop), Y(D), above, theme.ring))
    end
    sort!(lines; by = first)
    io = IOBuffer()
    print(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$W" height="$H" viewBox="0 0 $W $H" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif">""")
    label(x, y, s; anchor = "middle", colour = theme.muted) = @sprintf("<text x=\"%.1f\" y=\"%.1f\" fill=\"%s\" font-size=\"21\" text-anchor=\"%s\">%s</text>", x, y, colour, anchor, s)
    for s = 80:20:140
        print(io, "<line x1=\"$left\" y1=\"$(Y(s))\" x2=\"$right\" y2=\"$(Y(s))\" stroke=\"$(theme.grid)\"/>", label(left - 12, Y(s) + 7, string(s); anchor = "end"))
    end
    for (j, name) in ((1, "today"), (steps ÷ 2 + 1, "6 months"), (steps + 1, "1 year"))
        print(io, label(X(j), bottom + 34, name))
    end
    foreach(l -> print(io, l[2:end]), lines)
    for (s, name) in ((K, "strike"), (D, "barrier"))
        print(io, "<line x1=\"$left\" y1=\"$(Y(s))\" x2=\"$(right + 8)\" y2=\"$(Y(s))\" stroke=\"$(theme.text)\" stroke-width=\"1.6\" stroke-dasharray=\"7 6\"/>", label(W, Y(s) - 10, name; anchor = "end", colour = theme.text))
    end
    foreach(d -> print(io, d), dots)
    print(io, label(left, top - 8, "spot"; anchor = "start"), "</svg>")
    return String(take!(io))
end

let page = from_page(page_module("index.md", "home", :paths), :paths, :option)
    for (name, theme) in pairs(THEMES)
        write(joinpath(FIGURES, "hero-$name.svg"), hero_svg(theme, page))
    end
end

# ---------- Choose a model: the smile of each model, with the parameters of its card ----------

let S0 = 100.0, r = 0.02, d = 0.01, T = 1.0
    models = [
        "Heston" => HestonProcess(0.3, 0.2, 0.0, 1.5, -0.7, 0.04),
        "Merton" => MertonProcess(0.2, 1.0, -0.1, 0.15),
        "Kou" => KouProcess(0.2, 1.0, 0.4, 10.0, 8.0),
        "Variance Gamma" => VarianceGammaProcess(0.2, -0.1, 0.2),
        "Normal Inverse Gaussian" => NormalInverseGaussianProcess(0.2, -0.1, 0.2),
        "Shifted lognormal mixture" => ShiftedProcess(LogNormalMixture((0.15, 0.3), (0.6,)), -0.3),
    ]
    strikes = collect(70.0:5.0:140.0)
    is_call = strikes .>= S0
    mc = MonteCarloConfiguration(400_000, 50; sampling = AntitheticMC())
    smiles = map(models) do (_, model)
        prices = pricer(model, Underlying(S0, d), ZeroRate(r), mc, EuropeanOptionSmile(T, strikes, is_call))
        return 100 .* blsimpv.(S0, strikes, r, T, prices, d, is_call)
    end
    save_themes("smiles") do theme
        panels = map(enumerate(models)) do (n, (name, _))
            p = base_plot(theme; title = name, legend = false, xlims = (68, 142), ylims = (12, 36), yticks = ([20, 30], n in (1, 4) ? ["20%", "30%"] : ["", ""]), xticks = ([80, 100, 120, 140], n > 3 ? ["80", "100", "120", "140"] : fill("", 4)), xlabel = n == 5 ? "strike, for a spot of 100" : "", ylabel = n in (1, 4) ? "implied volatility" : "", left_margin = 1Plots.mm, bottom_margin = 1Plots.mm)
            hline!(p, [20]; color = theme.quiet, linewidth = 1.5)
            plot!(p, strikes, smiles[n]; color = theme.series[1], linewidth = 2.5)
            p
        end
        plot(panels...; layout = (2, 3), size = (820, 440), background_color = :transparent)
    end
end

# ---------- Times, measured by hand: src/assets/measurements.toml ----------

const MEASURED = TOML.parsefile(joinpath(@__DIR__, "src", "assets", "measurements.toml"))
note(text) = HTML("<p class=\"fc-machine\">$text</p>")
function scaling_note()
    (; cpu, gpu, versions, measured) = (; (Symbol(k) => v for (k, v) in MEASURED["scaling"])...)
    return note("European call in Black–Scholes, 50 time steps. Measured in $measured with $versions on a laptop: $cpu, and $gpu, a small card. A faster one wins earlier.")
end
function gradient_note()
    (; cpu, versions, measured) = (; (Symbol(k) => v for (k, v) in MEASURED["gradient"])...)
    return note("European call, 2,000 paths of 10 steps, after the first call. Measured in $measured on a laptop ($cpu) with $versions.")
end

save_themes("scaling") do theme
    data = MEASURED["scaling"]
    series = [("CPU", data["cpu_float64"], theme.quiet, 1), ("GPU, Float64", data["gpu_float64"], theme.series[2], 2), ("GPU, Float32", data["gpu_float32"], theme.series[1], 3)]
    paths = data["paths"]
    p = base_plot(theme; title = "Time of a price, by number of paths", xscale = :log10, yscale = :log10, xlims = (700, 5e6), xticks = (paths, ["1,000", "10,000", "100,000", "1,000,000"]), yticks = ([1, 10, 100, 1000], ["1 ms", "10 ms", "100 ms", "1 s"]), xlabel = "paths", legend = false, size = (760, 400))
    for (name, times, colour, k) in series
        plot!(p, paths, times; color = colour, linewidth = 2.5, marker = MARKERS[k], markersize = 6, markerstrokecolor = theme.ring, markerstrokewidth = 1)
        annotate!(p, 1.2e6, last(times), text(name, 10, theme.text, :left))
    end
    p
end

save_themes("gradient") do theme
    data = MEASURED["gradient"]
    names = ["one price", "ForwardDiff", "Enzyme", "Mooncake"]
    panels = map(enumerate(data["models"])) do (n, model)
        times = [data[key][n] for key in ("price", "forwarddiff", "enzyme", "mooncake")]
        p = base_plot(theme; title = model, legend = false, grid = false, xaxis = false, xticks = false, yticks = (1:4, n == 1 ? names : fill("", 4)), yflip = true, ylims = (0.4, 4.6), xlims = (0, 3.0), tickfontsize = 10, left_margin = n == 1 ? 8Plots.mm : 1Plots.mm)
        bar!(p, 1:4, times; orientation = :horizontal, bar_width = 0.5, color = [theme.quiet; fill(theme.series[1], 3)], linewidth = 0)
        for (i, t) in enumerate(times)
            annotate!(p, t + 0.06, i, text(@sprintf("%.2g ms", t), 10, theme.text, :left))
        end
        p
    end
    plot(panels...; layout = (1, 3), size = (820, 230), background_color = :transparent)
end
