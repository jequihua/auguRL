"""Public names shared by the source docstring and built reference checks."""

from dataclasses import dataclass
from importlib import import_module


@dataclass(frozen=True)
class ApiName:
    page: str
    public: str
    definition: str
    value: object


def public_names():
    paths = []
    for module_name in ("core", "evaluate", "objective", "solve", "io", "families.connectivity"):
        page = module_name.rsplit(".", 1)[-1]
        module = import_module(f"augurl.{module_name}")
        paths.extend((page, f"{module.__name__}.{name}") for name in module.__all__)
    paths.extend(
        [
            ("problem", "augurl.problem.Problem"),
            ("problem", "augurl.problem.Score"),
            ("problem", "augurl.problem.EndRule"),
            ("core", "augurl.core.interventions.Intervention"),
            ("evaluate", "augurl.evaluate.external.tool.ExternalToolEvaluator"),
            ("evaluate", "augurl.evaluate.external.tool.ExternalToolError"),
            ("io", "augurl.io.synthetic.write_synthetic_case"),
            ("rl", "augurl.rl.case_settings.CaseTrainingSettings"),
            ("rl", "augurl.rl.case_table.FeatureTable"),
            ("rl", "augurl.rl.case_training.train_case"),
            ("rl", "augurl.rl.case_training.train_from_yaml"),
            ("rl", "augurl.rl.case_judging.judge_case"),
            ("rl", "augurl.rl.case_agreement.agree_case"),
            ("rl", "augurl.rl.run_training.train_run"),
            ("rl", "augurl.rl.selftest.run_self_test"),
            ("rl", "augurl.rl.env.AugurlEnv"),
            ("rl", "augurl.rl.named.UnitFeatures"),
            ("rl", "augurl.rl.named.Columns"),
            ("rl", "augurl.rl.named.PlanView"),
            ("rl", "augurl.rl.train.build_training_config"),
            ("rl", "augurl.rl.train.training_session"),
            ("rl", "augurl.rl.models.RasterContextModule"),
            ("rl", "augurl.rl.models.UnitScorerModule"),
            ("connectivity", "augurl.families.connectivity.adapter.ReferenceEvaluator"),
            ("connectivity", "augurl.families.connectivity.graphab.GraphabEvaluator"),
            ("connectivity", "augurl.families.connectivity.graphab.GraphabError"),
            ("connectivity", "augurl.families.connectivity.landscape.Restore"),
            ("connectivity", "augurl.families.connectivity.landscape.connectivity_landscape"),
            ("connectivity", "augurl.families.connectivity.features.RestorationFeatures"),
            ("designation", "augurl.families.designation.problem.designation_problem"),
            ("designation", "augurl.families.designation.problem.toy_designation_problem"),
            ("designation", "augurl.families.designation.exact.solve_designation"),
            ("designation", "augurl.families.designation.exact.regret_bracket"),
            ("designation", "augurl.families.designation.exact.MilpResult"),
            ("designation", "augurl.families.designation.exact.CertificateError"),
            ("designation", "augurl.families.designation.habitat.HabitatEvaluator"),
            ("designation", "augurl.families.designation.shortfall.ShortfallObjective"),
            ("designation", "augurl.families.designation.features.designation_features"),
            ("designation", "augurl.families.designation.features.designation_plan_features"),
        ]
    )
    for page, public in paths:
        module_name, name = public.rsplit(".", 1)
        value = getattr(import_module(module_name), name)
        if public == "augurl.evaluate.EVALUATORS":
            definition = "augurl.evaluate.base.EVALUATORS"
        else:
            definition = f"{value.__module__}.{value.__name__}"
        yield ApiName(page, public, definition, value)
