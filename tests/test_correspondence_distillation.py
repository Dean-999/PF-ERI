import math

import pytest
import torch
from torch.nn import functional as F

from pferi.correspondence_distillation import symmetric_distillation_loss


def test_rectangular_row_and_column_cross_entropy_and_gradient_match_analytic_oracle():
    student_values = torch.tensor(
        [[0.2, -0.4, 0.8], [-0.7, 0.1, 0.5]], dtype=torch.float64
    )
    teacher = torch.tensor(
        [[-0.1, 0.9, 0.3], [0.6, -0.2, 0.4]], dtype=torch.float64
    )
    temperature = 0.7
    student = student_values.clone().requires_grad_()

    loss = symmetric_distillation_loss(student, teacher, temperature=temperature)
    gradient, = torch.autograd.grad(loss, student)

    student_row = F.softmax(student_values / temperature, dim=-1)
    teacher_row = F.softmax(teacher / temperature, dim=-1)
    student_column = F.softmax(student_values.T / temperature, dim=-1).T
    teacher_column = F.softmax(teacher.T / temperature, dim=-1).T
    expected_loss = 0.5 * (
        -(teacher_row * F.log_softmax(student_values / temperature, dim=-1))
        .sum(dim=-1)
        .mean()
    ) + 0.5 * (
        -(teacher_column * F.log_softmax(student_values.T / temperature, dim=-1).T)
        .sum(dim=0)
        .mean()
    )
    expected_gradient = (
        0.5 * (student_row - teacher_row) / (temperature * student_values.shape[0])
        + 0.5 * (student_column - teacher_column) / (temperature * student_values.shape[1])
    )

    torch.testing.assert_close(loss, expected_loss, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(gradient, expected_gradient, rtol=1e-12, atol=1e-12)


def test_transposing_both_similarity_grids_preserves_loss():
    student = torch.tensor([[0.1, 1.2, -0.4], [0.7, -0.2, 0.5]])
    teacher = torch.tensor([[0.8, -0.1, 0.3], [0.2, 0.9, -0.5]])

    loss = symmetric_distillation_loss(student, teacher, temperature=0.8)
    transposed = symmetric_distillation_loss(student.T, teacher.T, temperature=0.8)

    torch.testing.assert_close(loss, transposed)


def test_equal_student_and_incorrect_teacher_ranking_has_teacher_entropy_and_zero_gradient():
    teacher = torch.tensor([[0.0, 2.0, -1.0], [1.5, 0.0, -0.5]], requires_grad=True)
    student = teacher.detach().clone().requires_grad_()
    known_correct_candidate_for_first_query = 0

    loss = symmetric_distillation_loss(student, teacher, temperature=1.0)
    student_gradient, teacher_gradient = torch.autograd.grad(
        loss, (student, teacher), allow_unused=True
    )
    teacher_row = F.softmax(teacher.detach(), dim=-1)
    teacher_column = F.softmax(teacher.detach().T, dim=-1)
    teacher_entropy = 0.5 * (
        -(teacher_row * teacher_row.log()).sum(dim=-1).mean()
    ) + 0.5 * (-(teacher_column * teacher_column.log()).sum(dim=-1).mean())

    assert teacher[0].argmax().item() != known_correct_candidate_for_first_query
    assert loss.item() > 0
    torch.testing.assert_close(loss, teacher_entropy)
    torch.testing.assert_close(student_gradient, torch.zeros_like(student))
    assert teacher_gradient is None


def test_candidate_without_point_annotation_changes_dense_response_loss():
    teacher = torch.tensor([[0.4, -0.1, 0.2], [-0.3, 0.5, 0.1]])
    student = teacher.clone()
    base = symmetric_distillation_loss(student, teacher, temperature=0.9)
    student[0, 2] += 0.7
    changed = symmetric_distillation_loss(student, teacher, temperature=0.9)

    assert changed.item() > base.item()


def test_cross_image_loss_gives_restorative_gradient_after_gram_preserving_shared_map():
    root_two = math.sqrt(2.0)
    a = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    b = torch.tensor(
        [[1 / root_two, 0.0, 1 / root_two, 0.0],
         [0.0, 1 / root_two, 0.0, 1 / root_two]]
    )
    shared_map = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, root_two], [root_two, -1.0]]
    )
    mapped_a, mapped_b = a @ shared_map, b @ shared_map
    teacher = a @ b.T
    student_values = mapped_a @ mapped_b.T
    student = student_values.clone().requires_grad_()

    assert torch.argmax(teacher, dim=1).tolist() == [0, 1]
    assert torch.argmax(student_values, dim=1).tolist() == [1, 0]
    torch.testing.assert_close(a @ a.T, mapped_a @ mapped_a.T)
    torch.testing.assert_close(b @ b.T, mapped_b @ mapped_b.T)

    loss = symmetric_distillation_loss(student, teacher, temperature=1.0)
    gradient, = torch.autograd.grad(loss, student)
    repaired = (student - 0.1 * gradient).detach()

    assert loss.item() > 0
    assert gradient[0, 0] < 0 < gradient[0, 1]
    assert gradient[1, 0] > 0 > gradient[1, 1]
    assert symmetric_distillation_loss(repaired, teacher, temperature=1.0) < loss


def test_already_softmaxed_cross_entropy_with_wrong_class_axis_is_not_the_objective():
    student = torch.tensor([[0.1, 1.1, -0.7], [0.5, -0.6, 0.2]], dtype=torch.float64)
    teacher = torch.tensor([[0.7, -0.1, 0.2], [-0.5, 0.8, 0.1]], dtype=torch.float64)
    temperature = 0.9
    student_variable = student.clone().requires_grad_()
    actual = symmetric_distillation_loss(
        student_variable, teacher, temperature=temperature
    )
    actual_gradient, = torch.autograd.grad(actual, student_variable)

    wrong_variable = student.clone().requires_grad_()
    wrong_row = F.softmax(wrong_variable / temperature, dim=-1)
    wrong_teacher_row = F.softmax(teacher / temperature, dim=-1)
    wrong_loss = 0.5 * (
        F.cross_entropy(wrong_row.unsqueeze(0), wrong_teacher_row.unsqueeze(0))
        + F.cross_entropy(wrong_row.T.unsqueeze(0), wrong_teacher_row.T.unsqueeze(0))
    )
    wrong_gradient, = torch.autograd.grad(wrong_loss, wrong_variable)

    assert not torch.isclose(actual, wrong_loss, rtol=1e-5, atol=1e-5)
    assert not torch.allclose(actual_gradient, wrong_gradient, rtol=1e-5, atol=1e-5)


def test_student_gradients_match_finite_differences():
    student = torch.tensor(
        [[0.1, 1.2, -0.4], [0.7, -0.2, 0.5]],
        dtype=torch.float64,
        requires_grad=True,
    )
    teacher = torch.tensor([[0.3, -0.1, 0.6], [0.8, -0.5, 0.2]], dtype=torch.float64)

    assert torch.autograd.gradcheck(
        lambda values: symmetric_distillation_loss(values, teacher, temperature=0.7),
        (student,),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_preserves_input_dtype_device_and_finite_gradients(dtype):
    student = torch.tensor([[0.2, -0.4, 0.8], [-0.7, 0.1, 0.5]], dtype=dtype)
    teacher = torch.tensor([[-0.1, 0.9, 0.3], [0.6, -0.2, 0.4]], dtype=dtype)
    student.requires_grad_()

    loss = symmetric_distillation_loss(student, teacher, temperature=0.7)
    gradient, = torch.autograd.grad(loss, student)

    assert loss.dtype == gradient.dtype == dtype
    assert loss.device == gradient.device == student.device
    assert torch.isfinite(loss)
    assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("dtype, magnitude", [(torch.float32, 1e38), (torch.float64, 1e300)])
def test_large_representable_cross_entropy_stays_finite(dtype, magnitude):
    teacher = torch.tensor([[magnitude, -magnitude], [-magnitude, magnitude]], dtype=dtype)
    student = -teacher
    student.requires_grad_()

    loss = symmetric_distillation_loss(student, teacher, temperature=1.0)
    gradient, = torch.autograd.grad(loss, student)

    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(2 * magnitude, rel=1e-6)
    assert torch.isfinite(gradient).all()


def test_rejects_loss_that_cannot_be_represented_in_output_dtype():
    teacher = torch.tensor([[40000.0, -40000.0], [-40000.0, 40000.0]], dtype=torch.float16)
    student = -teacher

    with pytest.raises(ValueError, match="distillation loss is not finite"):
        symmetric_distillation_loss(student, teacher, temperature=1.0)


def test_rejects_malformed_mismatched_and_nonfinite_inputs():
    valid = torch.zeros((2, 3))
    with pytest.raises(TypeError, match="floating-point tensor"):
        symmetric_distillation_loss(torch.ones((2, 3), dtype=torch.int64), valid, temperature=1)
    with pytest.raises(TypeError, match="floating-point tensor"):
        symmetric_distillation_loss(valid, torch.ones((2, 3), dtype=torch.int64), temperature=1)
    with pytest.raises(ValueError, match="nonempty two-dimensional"):
        symmetric_distillation_loss(torch.empty((0, 3)), torch.empty((0, 3)), temperature=1)
    with pytest.raises(ValueError, match="same shape"):
        symmetric_distillation_loss(valid, torch.zeros((3, 2)), temperature=1)
    with pytest.raises(ValueError, match="same dtype"):
        symmetric_distillation_loss(valid, valid.double(), temperature=1)
    with pytest.raises(ValueError, match="same device"):
        symmetric_distillation_loss(valid, torch.empty((2, 3), device="meta"), temperature=1)
    with pytest.raises(ValueError, match="student_similarity must contain only finite"):
        symmetric_distillation_loss(valid.clone().fill_(float("nan")), valid, temperature=1)
    with pytest.raises(ValueError, match="teacher_similarity must contain only finite"):
        symmetric_distillation_loss(valid, valid.clone().fill_(float("inf")), temperature=1)


@pytest.mark.parametrize("temperature", [0, -1, True, float("nan"), float("inf")])
def test_rejects_invalid_temperature(temperature):
    with pytest.raises(ValueError, match="temperature"):
        symmetric_distillation_loss(torch.zeros((1, 2)), torch.zeros((1, 2)), temperature=temperature)


def test_rejects_unrepresentable_temperature_scale_and_scaled_logits():
    with pytest.raises(ValueError, match="scale is not representable"):
        symmetric_distillation_loss(
            torch.zeros((1, 2), dtype=torch.float32),
            torch.zeros((1, 2), dtype=torch.float32),
            temperature=1e-40,
        )
    largest = torch.finfo(torch.float32).max
    with pytest.raises(ValueError, match="scaled similarity"):
        symmetric_distillation_loss(
            torch.tensor([[largest, 0.0]]), torch.zeros((1, 2)), temperature=1e-6
        )
    with pytest.raises(ValueError, match="student log probabilities must be finite"):
        symmetric_distillation_loss(
            torch.tensor([[-largest, largest]]), torch.tensor([[1.0, -1.0]]), temperature=1
        )
