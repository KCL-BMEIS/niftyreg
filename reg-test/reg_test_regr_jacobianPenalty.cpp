#include "reg_test_common.h"
#include "CudaF3dContent.h"

/**
 *  Jacobian-determinant penalty (reg_f3d -jl) CPU vs CUDA regression test.
 *
 *  The value needs the world-to-voxel matrix of the grid (it maps the voxel-space spline derivatives
 *  to mm), while the gradient and the folding correction map voxel-space quantities back to mm and
 *  need the voxel-to-world matrix. Swapping the two only cancels for a grid with unit spacing and an
 *  identity orientation, so every case here uses a grid spacing other than 1 mm, and the oblique case
 *  adds a flipped, rotated, anisotropic orientation.
**/

class JacobianPenaltyTest {
protected:
    // name, valueCpu, valueCuda, gradientCpu, gradientCuda, foldingValueCpu, foldingValueCuda
    using TestCase = std::tuple<std::string, double, double, NiftiImage, NiftiImage, double, double>;
    // name, valueCpu, valueCuda, gridCpu, gridCuda, gridBefore
    using FoldingCase = std::tuple<std::string, double, double, NiftiImage, NiftiImage, NiftiImage>;

    inline static vector<TestCase> testCases;
    inline static vector<FoldingCase> foldingCases;

    // Anisotropic voxels, x flipped (positive-determinant, RAS-like storage) and a rotation
    static mat44 ObliqueSform(int dim) {
        mat44 m;
        Mat44Eye(&m);
        const float c = cosf(0.3f), s = sinf(0.3f);
        const float dx = 1.4f, dy = 0.8f, dz = 1.9f;
        m.m[0][0] = -c * dx; m.m[0][1] = -s * dy;
        m.m[1][0] = -s * dx; m.m[1][1] = c * dy;
        if (dim == 3) m.m[2][2] = dz;
        m.m[0][3] = 12.5f; m.m[1][3] = -3.25f; m.m[2][3] = dim == 3 ? -2.75f : 0.f;
        return m;
    }

    static NiftiImage MakeReference(int dim, bool oblique) {
        constexpr NiftiImage::dim_t size = 12;
        vector<NiftiImage::dim_t> refDim(dim, size);
        NiftiImage reference(refDim, NIFTI_TYPE_FLOAT32);
        if (oblique) {
            setSform(reference, ObliqueSform(dim));
            reference->dx = reference->pixdim[1] = 1.4f;
            reference->dy = reference->pixdim[2] = 0.8f;
            reference->dz = reference->pixdim[3] = dim == 3 ? 1.9f : 1.f;
        } else {
            setIdentitySform(reference);
        }
        return reference;
    }

public:
    JacobianPenaltyTest() {
        if (!testCases.empty())
            return;

        std::mt19937 gen(0);
        // Small enough to keep every determinant positive, so the log penalty is defined everywhere
        std::uniform_real_distribution<float> distr(-0.15f, 0.15f);
        constexpr float weight = 1.f;

        Platform platformCpu(PlatformType::Cpu);
        Platform platformCuda(PlatformType::Cuda);

        for (const int dim : { 2, 3 }) {
            for (const bool oblique : { false, true }) {
                NiftiImage reference = MakeReference(dim, oblique);
                NiftiImage floating(reference);
                // Grid spacing 2.5 voxels: not 1 mm, so the two matrices cannot coincide
                NiftiImage controlPointGrid = CreateControlPointGrid(reference, 2.5f);
                auto cpgPtr = controlPointGrid.data();
                for (size_t j = 0; j < controlPointGrid.nVoxels(); j++)
                    cpgPtr[j] = static_cast<float>(cpgPtr[j]) + distr(gen);

                for (const bool approx : { true, false }) {
                    const std::string testName = std::to_string(dim) + "D " + (oblique ? "oblique" : "axial") +
                                                 (approx ? " approx" : " exact");

                    NiftiImage referenceCpu(reference), referenceCuda(reference);
                    NiftiImage floatingCpu(floating), floatingCuda(floating);
                    NiftiImage cpgCpu(controlPointGrid), cpgCuda(controlPointGrid);
                    unique_ptr<F3dContent> contentCpu{ new F3dContent(
                        referenceCpu, floatingCpu, cpgCpu, nullptr, nullptr, nullptr, sizeof(float)) };
                    unique_ptr<F3dContent> contentCuda{ new CudaF3dContent(
                        referenceCuda, floatingCuda, cpgCuda, nullptr, nullptr, nullptr, sizeof(float)) };
                    unique_ptr<Compute> computeCpu{ platformCpu.CreateCompute(*contentCpu) };
                    unique_ptr<Compute> computeCuda{ platformCuda.CreateCompute(*contentCuda) };

                    const double valueCpu = computeCpu->GetJacobianPenaltyTerm(approx);
                    const double valueCuda = computeCuda->GetJacobianPenaltyTerm(approx);
                    computeCpu->JacobianPenaltyTermGradient(weight, approx);
                    computeCuda->JacobianPenaltyTermGradient(weight, approx);
                    // Without folding the correction leaves the grid alone and returns the penalty value,
                    // which reg_f3d then uses as the -jl term
                    const double foldingValueCpu = computeCpu->CorrectFolding(approx);
                    const double foldingValueCuda = computeCuda->CorrectFolding(approx);

                    testCases.push_back({ testName, valueCpu, valueCuda,
                                          NiftiImage(contentCpu->GetTransformationGradient()),
                                          NiftiImage(contentCuda->GetTransformationGradient()),
                                          foldingValueCpu, foldingValueCuda });
                }
            }
        }

        // Folding correction: one control point is pushed past its neighbour along x, which folds the
        // transformation around it
        for (const int dim : { 2, 3 }) {
            for (const bool oblique : { false, true }) {
                NiftiImage reference = MakeReference(dim, oblique);
                NiftiImage floating(reference);
                NiftiImage controlPointGrid = CreateControlPointGrid(reference, 2.5f);
                const auto nx = controlPointGrid->nx, ny = controlPointGrid->ny, nz = controlPointGrid->nz;
                const size_t nodeNumber = static_cast<size_t>(nx) * ny * nz;
                const size_t node = (nz / 2 * ny + ny / 2) * nx + nx / 2;
                auto cpgPtr = controlPointGrid.data();
                for (int c = 0; c < dim; c++) {
                    const double here = cpgPtr[node + c * nodeNumber];
                    const double next = cpgPtr[node + 1 + c * nodeNumber];
                    cpgPtr[node + c * nodeNumber] = here + 8 * (next - here);
                }

                for (const bool approx : { true, false }) {
                    const std::string testName = std::to_string(dim) + "D " + (oblique ? "oblique" : "axial") +
                                                 (approx ? " approx" : " exact") + " folding";
                    NiftiImage referenceCpu(reference), referenceCuda(reference);
                    NiftiImage floatingCpu(floating), floatingCuda(floating);
                    NiftiImage cpgCpu(controlPointGrid), cpgCuda(controlPointGrid);
                    unique_ptr<F3dContent> contentCpu{ new F3dContent(
                        referenceCpu, floatingCpu, cpgCpu, nullptr, nullptr, nullptr, sizeof(float)) };
                    unique_ptr<F3dContent> contentCuda{ new CudaF3dContent(
                        referenceCuda, floatingCuda, cpgCuda, nullptr, nullptr, nullptr, sizeof(float)) };
                    unique_ptr<Compute> computeCpu{ platformCpu.CreateCompute(*contentCpu) };
                    unique_ptr<Compute> computeCuda{ platformCuda.CreateCompute(*contentCuda) };

                    const double valueCpu = computeCpu->CorrectFolding(approx);
                    const double valueCuda = computeCuda->CorrectFolding(approx);
                    foldingCases.push_back({ testName, valueCpu, valueCuda,
                                             NiftiImage(contentCpu->GetControlPointGrid()),
                                             NiftiImage(contentCuda->GetControlPointGrid()),
                                             NiftiImage(controlPointGrid) });
                }
            }
        }
    }
};

TEST_CASE_METHOD(JacobianPenaltyTest, "Regression Jacobian Penalty", "[regression]") {
    for (auto&& testCase : testCases) {
        auto&& [testName, valueCpu, valueCuda, gradCpu, gradCuda, foldingValueCpu, foldingValueCuda] = testCase;
        SECTION(testName) {
            NR_COUT << "\n**************** Section " << testName << " ****************" << std::endl;
            NR_COUT << std::setprecision(8) << "Value cpu=" << valueCpu << " cuda=" << valueCuda << std::endl;
            REQUIRE(valueCpu > 0);
            REQUIRE(abs(valueCpu - valueCuda) <= 1e-3 * valueCpu);
            NR_COUT << "Folding-correction value cpu=" << foldingValueCpu << " cuda=" << foldingValueCuda << std::endl;
            REQUIRE(abs(foldingValueCpu - valueCpu) <= 1e-6 * valueCpu);
            REQUIRE(abs(foldingValueCpu - foldingValueCuda) <= 1e-3 * foldingValueCpu);

            const auto gradCpuPtr = gradCpu.data();
            const auto gradCudaPtr = gradCuda.data();
            REQUIRE(gradCpu.nVoxels() == gradCuda.nVoxels());
            double maxAbs = 0, maxDiff = 0;
            for (size_t i = 0; i < gradCpu.nVoxels(); ++i) {
                maxAbs = std::max(maxAbs, abs(static_cast<double>(gradCpuPtr[i])));
                maxDiff = std::max(maxDiff, abs(static_cast<double>(gradCpuPtr[i]) - static_cast<double>(gradCudaPtr[i])));
            }
            NR_COUT << "Gradient max|cpu|=" << maxAbs << " max|cpu-cuda|=" << maxDiff << std::endl;
            REQUIRE(maxAbs > 0);
            REQUIRE(maxDiff <= 1e-3 * maxAbs);
        }
    }
    for (auto&& foldingCase : foldingCases) {
        auto&& [testName, valueCpu, valueCuda, gridCpu, gridCuda, gridBefore] = foldingCase;
        SECTION(testName) {
            NR_COUT << "\n**************** Section " << testName << " ****************" << std::endl;
            const auto cpuPtr = gridCpu.data();
            const auto cudaPtr = gridCuda.data();
            const auto beforePtr = gridBefore.data();
            double maxMoveCpu = 0, maxDiff = 0;
            for (size_t i = 0; i < gridCpu.nVoxels(); ++i) {
                maxMoveCpu = std::max(maxMoveCpu, abs(static_cast<double>(cpuPtr[i]) - static_cast<double>(beforePtr[i])));
                maxDiff = std::max(maxDiff, abs(static_cast<double>(cpuPtr[i]) - static_cast<double>(cudaPtr[i])));
            }
            NR_COUT << std::setprecision(8) << "Value cpu=" << valueCpu << " cuda=" << valueCuda
                    << " max correction cpu=" << maxMoveCpu << " max|cpu-cuda|=" << maxDiff << std::endl;
            // The fold is there, so the CPU correction moves control points
            REQUIRE(maxMoveCpu > 0);
            REQUIRE(maxDiff <= 1e-3 * maxMoveCpu);
        }
    }
}
