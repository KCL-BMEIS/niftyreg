#include "reg_test_common.h"
#include "CudaF3dContent.h"

/**
 *  Jacobian-determinant penalty (reg_f3d -jl) CPU vs CUDA regression test.
 *
 *  The determinants come from inv(A)·J, A being the grid voxel-to-world matrix, and the gradient and
 *  the folding correction map the cofactor term to mm through inv(A)^T. Each platform builds these
 *  matrices from the header itself, and a grid with unit spacing and an identity orientation makes
 *  A, inv(A) and inv(A)^T all equal, which would hide a mix-up. Every case here therefore uses a grid
 *  spacing other than 1 mm, and the oblique cases add a flipped, rotated, anisotropic orientation,
 *  stored once in the sform and once in the qform only. The last case gives the grid the affine
 *  extensions reg_f3d -vel sets from an input affine, so that the reference voxels are mapped into
 *  the grid through the first one and the exact mode cannot assume the two are aligned.
 *
 *  Both platforms sharing the same wrong convention would still pass here: reg_test_jacobianPenalty
 *  checks the CPU gradient and the CPU folding-correction direction against finite differences.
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

    // The oblique orientation is stored either in the sform or, with sform_code 0, in the qform only,
    // which both platforms read when the grid has no sform
    enum class Geometry { Axial, Oblique, ObliqueQform, ObliqueAffineExtension };
    static constexpr Geometry Geometries[] = { Geometry::Axial, Geometry::Oblique, Geometry::ObliqueQform,
                                               Geometry::ObliqueAffineExtension };
    static const char* GeometryName(Geometry geometry) {
        switch (geometry) {
        case Geometry::Axial: return "axial";
        case Geometry::Oblique: return "oblique";
        case Geometry::ObliqueQform: return "oblique qform";
        default: return "oblique affine extension";
        }
    }

    // Grid spacing 2.5 voxels, so that A, inv(A) and inv(A)^T all differ. With an affine extension the
    // grid is the forward grid reg_f3d -vel creates from an input affine (scaling, shear, rotation)
    static NiftiImage MakeGrid(const NiftiImage& reference, Geometry geometry) {
        if (geometry != Geometry::ObliqueAffineExtension)
            return CreateControlPointGrid(reference, 2.5f);
        mat44 affine;
        Mat44Eye(&affine);
        affine.m[0][0] = 1.06f; affine.m[0][1] = 0.08f; affine.m[0][3] = 2.f;
        affine.m[1][0] = -0.05f; affine.m[1][1] = 0.95f; affine.m[1][3] = -1.5f;
        if (reference->nz > 1) {
            affine.m[0][2] = -0.04f; affine.m[1][2] = 0.06f;
            affine.m[2][0] = 0.03f; affine.m[2][1] = -0.02f; affine.m[2][2] = 1.03f; affine.m[2][3] = 0.7f;
        }
        const float spacing[3] = { 2.5f * reference->dx, 2.5f * reference->dy, 2.5f * reference->dz };
        NiftiImage grid, backward;
        reg_createSymmetricControlPointGrids<float>(grid, backward, reference, reference, &affine, spacing);
        REQUIRE(grid->num_ext == 2);
        return grid;
    }

    static NiftiImage MakeReference(int dim, Geometry geometry) {
        constexpr NiftiImage::dim_t size = 12;
        vector<NiftiImage::dim_t> refDim(static_cast<size_t>(dim), size);
        NiftiImage reference(refDim, NIFTI_TYPE_FLOAT32);
        if (geometry == Geometry::Oblique || geometry == Geometry::ObliqueAffineExtension) {
            setSform(reference, ObliqueSform(dim));
            reference->dx = reference->pixdim[1] = 1.4f;
            reference->dy = reference->pixdim[2] = 0.8f;
            reference->dz = reference->pixdim[3] = dim == 3 ? 1.9f : 1.f;
        } else if (geometry == Geometry::ObliqueQform) {
            setQform(reference, ObliqueSform(dim));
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
            for (const Geometry geometry : Geometries) {
                NiftiImage reference = MakeReference(dim, geometry);
                NiftiImage floating(reference);
                NiftiImage controlPointGrid = MakeGrid(reference, geometry);
                auto cpgPtr = controlPointGrid.data();
                for (size_t j = 0; j < controlPointGrid.nVoxels(); j++)
                    cpgPtr[j] = static_cast<float>(cpgPtr[j]) + distr(gen);

                for (const bool approx : { true, false }) {
                    const std::string testName = std::to_string(dim) + "D " + GeometryName(geometry) +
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
            for (const Geometry geometry : Geometries) {
                NiftiImage reference = MakeReference(dim, geometry);
                NiftiImage floating(reference);
                NiftiImage controlPointGrid = MakeGrid(reference, geometry);
                const auto nx = controlPointGrid->nx, ny = controlPointGrid->ny, nz = controlPointGrid->nz;
                const size_t nodeNumber = static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
                const size_t node = static_cast<size_t>((nz / 2 * ny + ny / 2) * nx + nx / 2);
                auto cpgPtr = controlPointGrid.data();
                for (int c = 0; c < dim; c++) {
                    const double here = cpgPtr[node + static_cast<size_t>(c) * nodeNumber];
                    const double next = cpgPtr[node + 1 + static_cast<size_t>(c) * nodeNumber];
                    cpgPtr[node + static_cast<size_t>(c) * nodeNumber] = here + 8 * (next - here);
                }

                for (const bool approx : { true, false }) {
                    const std::string testName = std::to_string(dim) + "D " + GeometryName(geometry) +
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
