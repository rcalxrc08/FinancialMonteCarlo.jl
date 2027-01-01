# The style of the plots of the tutorials, set by make.jl for all of them. They are drawn once for the two themes: the background is transparent, and
# the axes and the curves have colours that read on the dark one and on the light one.
default(
    size = (760, 420),
    background_color = :transparent,
    foreground_color = "#8590a6",
    foreground_color_legend = nothing,
    palette = ["#4080f0", "#e08a1e", "#12a886", "#d9557f", "#8f74f0"],
    linewidth = 2,
    markersize = 4,
    markerstrokewidth = 0,
    framestyle = :axes,
    grid = :y,
    gridalpha = 0.25,
    fontfamily = "sans-serif",
    titlelocation = :left,
    titlefontsize = 12,
    guidefontsize = 10,
    tickfontsize = 9,
    legendfontsize = 9,
    left_margin = 4Plots.mm,
    bottom_margin = 4Plots.mm,
)
# Documenter takes the SVG of a plot, a file next to the page, and not its HTML, which would repeat it inside the page
Base.showable(::MIME"text/html", ::Plots.Plot) = false
