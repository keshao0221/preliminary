"""NineToothed AdaLN and gated residual with the original BF16 store boundaries."""

import ninetoothed as nt
import ninetoothed.language as nl


TILE = 512


def adaln(output, activation, scale, shift):
    normalized = nl.cast(activation, nl.float32)
    scaled = nl.cast(normalized * nl.cast(scale, nl.float32), nl.bfloat16)
    summed = nl.cast(normalized + nl.cast(scaled, nl.float32), nl.bfloat16)
    output = nl.cast(summed, nl.float32) + nl.cast(shift, nl.float32)


def gated_residual(output, residual, gate, branch):
    product = nl.cast(nl.cast(gate, nl.float32) * nl.cast(branch, nl.float32), nl.bfloat16)
    output = nl.cast(residual, nl.float32) + nl.cast(product, nl.float32)


for application, arguments in ((adaln, ("output", "activation", "scale", "shift")),
                               (gated_residual, ("output", "residual", "gate", "branch"))):
    application.__annotations__ = {
        argument: nt.Tensor(2, name=f"{position}_{argument}").tile((1, TILE))
        for position, argument in zip("abcd", arguments)
    }
