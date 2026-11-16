"""
Tests for the set up of a training run, src/training/teacher.py and
src/training/student.py: what is built, what is loaded and what is written
down before the first step is taken.
"""

import os
import sys

import pytest
import torch
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from conftest import add_diffusion_entries  # noqa: E402

from src import diffusion  # noqa: E402
from src.training import student, teacher  # noqa: E402
from src.training import utils as training_utils  # noqa: E402


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def add_training_entries(config, output_path):
    """What a run reads from the config on top of what a model reads."""
    add_diffusion_entries(config)
    config["output_path"] = str(output_path)
    config["training"].update(
        {
            "shuffle_data": False,
            "num_workers": 0,
            "optimiser": "Adam",
            "optimiser_kwargs": {"lr": 1e-3},
            "cm_random_init": False,
            "sigma_sample_density": {"type": "lognormal", "mean": -1.2, "std": 1.2},
            "ema_power": 0.6667,
            "ema_max_value": 0.9999,
            "end_epoch": 10,
            "start_lr_multiplier": 1,
            "end_lr_multiplier": 0.001,
        }
    )
    return config


def randomise(model, seed):
    """Fresh weights, so that two models built alike can be told apart."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator))
    return model


def assert_same_weights(model, expected_state_dict):
    found = model.state_dict()
    assert found.keys() == expected_state_dict.keys()
    for name, expected in expected_state_dict.items():
        torch.testing.assert_close(found[name], expected, msg=name)


def differing_weights(model, other_state_dict):
    found = model.state_dict()
    return [
        name
        for name, other in other_state_dict.items()
        if not torch.equal(found[name], other)
    ]


@pytest.fixture
def run(tmp_path, padded_dataset):
    """A config on disk for a tiny run, and a teacher for it to distil."""
    config, _ = padded_dataset()
    add_training_entries(config, tmp_path / "out")
    config_path = str(tmp_path / "config.yaml")
    with open(config_path, "w") as handle:
        yaml.dump(config, handle)

    teacher = randomise(diffusion.Diffusion(config, distillation=False), seed=7)
    teacher_path = str(tmp_path / "teacher_model.pt")
    torch.save(teacher.state_dict(), teacher_path)
    return {
        "config": config,
        "config_path": config_path,
        "teacher": teacher,
        "teacher_path": teacher_path,
        "tmp_path": tmp_path,
    }


# --------------------------------------------------------------------------- #
# student.init_from_scratch
# --------------------------------------------------------------------------- #
class TestStudentInitFromScratch:
    def test_the_run_is_marked_as_a_student(self, run):
        setup = student.init_from_scratch(run["config_path"], run["teacher_path"])

        log_dir = setup["logger"].log_dir
        with open(os.path.join(log_dir, training_utils.RUN_INFO_NAME)) as handle:
            run_info = yaml.safe_load(handle)
        assert run_info["run_type"] == "student"
        assert run_info["distilled_roles"] == list(training_utils.DISTILLED_ROLES)

    def test_the_teacher_is_written_down(self, run):
        """Which teacher a student was distilled from is not recoverable from
        its checkpoints, so it goes into the run info."""
        setup = student.init_from_scratch(run["config_path"], run["teacher_path"])

        log_dir = setup["logger"].log_dir
        with open(os.path.join(log_dir, training_utils.RUN_INFO_NAME)) as handle:
            run_info = yaml.safe_load(handle)
        assert run_info["teacher_model_path"] == run["teacher_path"]

    def test_all_three_models_start_from_the_teacher(self, run):
        setup = student.init_from_scratch(run["config_path"], run["teacher_path"])

        expected = run["teacher"].state_dict()
        assert_same_weights(setup["teacher_model"], expected)
        assert_same_weights(setup["model"], expected)
        assert_same_weights(setup["ema_model"], expected)

    def test_only_the_online_model_is_trained(self, run):
        setup = student.init_from_scratch(run["config_path"], run["teacher_path"])

        assert all(p.requires_grad for p in setup["model"].parameters())
        assert not any(p.requires_grad for p in setup["ema_model"].parameters())
        assert not any(p.requires_grad for p in setup["teacher_model"].parameters())
        assert not setup["teacher_model"].training

    def test_cm_random_init_keeps_the_student_away_from_the_teacher(self, run):
        run["config"]["training"]["cm_random_init"] = True
        with open(run["config_path"], "w") as handle:
            yaml.dump(run["config"], handle)

        setup = student.init_from_scratch(run["config_path"], run["teacher_path"])

        expected = run["teacher"].state_dict()
        assert_same_weights(setup["teacher_model"], expected)
        assert differing_weights(setup["model"], expected)
        # online and target still start out as the same network
        assert_same_weights(setup["ema_model"], setup["model"].state_dict())

    def test_a_teacher_saved_whole_is_accepted(self, run):
        """Some teachers were saved with ``torch.save(model)`` rather than as
        their state dict."""
        whole_path = str(run["tmp_path"] / "whole_teacher_model.pt")
        torch.save(run["teacher"], whole_path)

        setup = student.init_from_scratch(run["config_path"], whole_path)

        assert_same_weights(setup["teacher_model"], run["teacher"].state_dict())
        assert_same_weights(setup["model"], run["teacher"].state_dict())

    def test_the_teacher_is_loaded_onto_the_device_of_the_run(self, run, mocker):
        """A teacher trained on a gpu has to load on a machine without one."""
        load = mocker.spy(student.torch, "load")

        student.init_from_scratch(run["config_path"], run["teacher_path"])

        assert load.call_args.kwargs["map_location"] == "cpu"


# --------------------------------------------------------------------------- #
# teacher.init_from_pretrained
# --------------------------------------------------------------------------- #
class TestTeacherResume:
    def saved_run(self, run):
        """A teacher run with one checkpoint, as train_teacher.py leaves it."""
        setup = teacher.init_from_scratch(run["config_path"])
        logger = setup["logger"]
        logger.add_step(epoch_number=0)
        logger.save()
        logger.checkpoint_model(
            setup["model"],
            setup["ema_model"],
            ema_sched=setup["ema_sched"],
            optimiser=setup["optimiser"],
            scheduler=setup["scheduler"],
        )
        (model_path,) = [
            os.path.join(logger.checkpoint_dir, name)
            for name in os.listdir(logger.checkpoint_dir)
            if name.endswith("_model.pt") and not name.endswith("_ema_model.pt")
        ]
        return setup, model_path

    def test_every_file_is_loaded_onto_the_device_of_the_run(self, run, mocker):
        """A run checkpointed on a gpu has to resume where there is none."""
        _, model_path = self.saved_run(run)
        load = mocker.spy(teacher.torch, "load")

        teacher.init_from_pretrained(model_path)

        assert load.call_count == 5
        for call in load.call_args_list:
            assert call.kwargs["map_location"] == "cpu"

    def test_the_weights_come_back(self, run):
        setup, model_path = self.saved_run(run)

        resumed = teacher.init_from_pretrained(model_path)

        assert_same_weights(resumed["model"], setup["model"].state_dict())
        assert_same_weights(resumed["ema_model"], setup["ema_model"].state_dict())
