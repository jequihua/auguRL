from contextlib import closing

from augurl.families.designation.problem import designation_problem


def test_designation_table_keeps_unit_geometry_without_raster_layers():
    with closing(designation_problem([[3], [2]], [1, 1], {"a": 5}, {"a": 1}, 2)) as problem:
        assert problem.landscape.shape == (1, 2)
        assert problem.landscape.layers == {}
        assert problem.initial_score.state.layers == {}
        assert problem.initial_score.state.domain_area == 2
