# One leaf of a plasma offset on Gauss-Hermite nodes, through _with_leaf (Phase 4.Q spec Section 7). The rows about
# _with_leaf and their pinned arrays (WD2, WD4b, GA2) and the check of the tables (EF3) use it. The including file must
# have `using TRUST`.

using TRUST: _leaf_si_path, _resolve_leaf, _leaf_value, _with_leaf

const _LO_HERMITE_NODES = (
    n1=(0.0,),
    n3=(-1.2247448713915890, 0.0, 1.2247448713915890),
    n5=(-2.0201828704560856, -0.9585724646138185, 0.0, 0.9585724646138185, 2.0201828704560856),
    n7=(-2.6519613568352334, -1.6735516287674714, -0.8162878828589647, 0.0,
        0.8162878828589647, 1.6735516287674714, 2.6519613568352334),
)
const _LO_HERMITE_WEIGHTS = (
    n1=(1.0,),
    n3=(0.1666666666666667, 0.6666666666666666, 0.1666666666666667),
    n5=(0.0112574113277207, 0.2220759220056127, 0.5333333333333333, 0.2220759220056127, 0.0112574113277207),
    n7=(0.0005482688559722, 0.0307571239675864, 0.2401231786050128, 0.4571428571428571,
        0.2401231786050128, 0.0307571239675864, 0.0005482688559722),
)

# `(weight, plasma)` pairs: `leaf` a boundary key, `width` the normal distribution's width in that key's unit (it may be a
# dual), `nodes` one of 1, 3, 5, 7. The order of the products is what the pinned arrays of GA2 and WD4b hold to the bit.
function _lo_samples(template, leaf::AbstractString, width, nodes::Integer)
    (path, factor) = _leaf_si_path(leaf)
    ref = _resolve_leaf(template, LeafPath(path))
    width_si = width * factor
    FT = float(typeof(width_si))
    key = Symbol("n$nodes")
    xi, w = _LO_HERMITE_NODES[key], _LO_HERMITE_WEIGHTS[key]
    return map(eachindex(xi)) do q
        offset = FT(width_si) * sqrt(FT(2)) * FT(xi[q])
        weight = FT(w[q]) / FT(sum(w))
        (weight, _with_leaf(template, ref, _leaf_value(template, ref) + offset))
    end
end
