"""Measure the connectivity of two habitat cells at opposite ends of a row."""

from augurl.families.connectivity import Kernel, connectivity

capacity = [[1, 0, 0, 1]]
resistance = [[1, 3, 3, 1]]
distance = 3
probability = 0.5
result = connectivity(capacity, resistance, cell_size=1, kernel=Kernel(distance, probability))

# The only path crosses three edges. Each costs the mean of its two resistances.
path_cost = (1 + 3) / 2 + (3 + 3) / 2 + (3 + 1) / 2
across = probability ** (path_cost / distance)
# Each end has unit capacity. Count left-left, left-right, right-left and right-right.
by_hand = 1 + across + across + 1

print(f"Package N: {result.numerator:.6g}")
print(f"By hand N: {by_hand:.6g}")
print("Equal to nine decimal places:", round(result.numerator, 9) == round(by_hand, 9))
