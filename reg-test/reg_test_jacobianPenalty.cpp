// OpenCL is not supported for this test
#undef USE_OPENCL

#include "reg_test_common.h"

/*
    The Jacobian-determinant penalty (reg_f3d -jl) gradient against central finite differences of its value.

    The value is the mean of log(det)^2 over the interior control points (approximation) or the reference
    voxels, with the determinants computed from inv(A)·J, A being the grid voxel-to-world matrix. Its gradient
    with respect to a node position in mm therefore maps the cofactor term through inv(A)^T. On an isotropic
    grid inv(A)^T, inv(A) and A differ by a scale only, so the grids here also include anisotropic voxels,
    alone and combined with a rotation and an x flip, where they also differ in direction. The CPU vs CUDA
    test (reg_test_regr_jacobianPenalty) cannot tell them apart if both platforms use the same matrix.
    One geometry stores its orientation in the qform only, as the library reads the qform when the grid has
    no sform. The last one gives the grid affine extensions, as reg_f3d -vel builds it from an input
    affine: the reference voxels are then mapped into the grid through the first extension, so the grid is
    not aligned with them.

    The folding correction moves every control point that influences a negative or zero determinant along
    the steepest increase of the sum of those determinants. Its direction is checked against central finite
    differences of that sum, with the determinants computed here from the spline definition.
*/

namespace {
struct Geometry { const char *name; float angle; bool anisotropic, flip, qformOnly, affineExtension; };
constexpr Geometry Geometries[] = {
    { "isotropic", 0.f, false, false, false, false },
    { "anisotropic", 0.f, true, false, false, false },
    { "anisotropic oblique flipped", 0.3f, true, true, false, false },
    { "anisotropic oblique flipped qform", 0.3f, true, true, true, false },
    { "anisotropic oblique flipped affine extension", 0.3f, true, true, false, true },
};

NiftiImage MakeReference(const int dim, const Geometry& geometry) {
    vector<NiftiImage::dim_t> dims(static_cast<size_t>(dim), 12);
    NiftiImage reference(dims, NIFTI_TYPE_FLOAT32);
    const float dx = geometry.anisotropic ? 1.4f : 1.f, dy = geometry.anisotropic ? 0.8f : 1.f, dz = geometry.anisotropic ? 1.9f : 1.f;
    const float c = cosf(geometry.angle), s = sinf(geometry.angle), f = geometry.flip ? -1.f : 1.f;
    mat44 sform;
    Mat44Eye(&sform);
    sform.m[0][0] = f * c * dx; sform.m[0][1] = -f * s * dy;
    sform.m[1][0] = s * dx;     sform.m[1][1] = c * dy;
    if (dim == 3) sform.m[2][2] = dz;
    sform.m[0][3] = 3.f; sform.m[1][3] = -2.f;
    if (geometry.qformOnly) {
        setQform(reference, sform);
    } else {
        setSform(reference, sform);
        reference->dx = reference->pixdim[1] = dx;
        reference->dy = reference->pixdim[2] = dy;
        reference->dz = reference->pixdim[3] = dim == 3 ? dz : 1.f;
    }
    return reference;
}

// Double-precision grid with a spacing of 2.5 voxels, so that it is neither unit-spaced nor aligned with
// the voxels. With an affine extension the grid is the forward grid reg_f3d -vel creates from an
// input affine (scaling, shear and rotation here): it carries the square root of the affine twice
NiftiImage MakeGrid(const NiftiImage& reference, const Geometry& geometry) {
    NiftiImage grid;
    if (geometry.affineExtension) {
        mat44 affine;
        Mat44Eye(&affine);
        affine.m[0][0] = 1.06f; affine.m[0][1] = 0.08f; affine.m[0][3] = 2.f;
        affine.m[1][0] = -0.05f; affine.m[1][1] = 0.95f; affine.m[1][3] = -1.5f;
        if (reference->nz > 1) {
            affine.m[0][2] = -0.04f; affine.m[1][2] = 0.06f;
            affine.m[2][0] = 0.03f; affine.m[2][1] = -0.02f; affine.m[2][2] = 1.03f; affine.m[2][3] = 0.7f;
        }
        const float spacing[3] = { 2.5f * reference->dx, 2.5f * reference->dy, 2.5f * reference->dz };
        NiftiImage backward;
        reg_createSymmetricControlPointGrids<float>(grid, backward, reference, reference, &affine, spacing);
    } else {
        grid = CreateControlPointGrid(reference, 2.5f);
    }
    grid.changeDatatype(NIFTI_TYPE_FLOAT64);
    if (geometry.affineExtension)
        REQUIRE(grid->num_ext == 2);
    return grid;
}

// Reference voxel indices to grid voxel indices, from the headers and the grid's first extension
mat44 ReferenceVoxelToGrid(const NiftiImage& reference, const NiftiImage& grid) {
    mat44 m = reference->sform_code > 0 ? reference->sto_xyz : reference->qto_xyz;
    if (grid->num_ext > 0)
        m = *reinterpret_cast<const mat44*>(grid->ext_list[0].edata) * m;
    return (grid->sform_code > 0 ? grid->sto_ijk : grid->qto_ijk) * m;
}
} // namespace

class JacobianPenaltyGradientFiniteDiffTest {
protected:
    // name, analytical, numerical
    using TestCase = std::tuple<std::string, NiftiImage, NiftiImage>;
    inline static vector<TestCase> testCases;

public:
    JacobianPenaltyGradientFiniteDiffTest() {
        if (!testCases.empty())
            return;

        constexpr float weight = 1.f;
        constexpr double h = 1e-3;
        std::mt19937 gen(0);
        // Small enough to keep every determinant positive, so the log penalty is defined everywhere
        std::uniform_real_distribution<double> distr(-0.3, 0.3);

        Platform platformCpu(PlatformType::Cpu);

        for (const int dim : { 2, 3 }) {
            for (const Geometry& geometry : Geometries) {
                NiftiImage reference = MakeReference(dim, geometry);
                NiftiImage floating(reference);
                // Double-precision grid so the finite differences resolve well below the gradient
                NiftiImage controlPointGrid = MakeGrid(reference, geometry);
                auto cpgInit = controlPointGrid.data();
                for (size_t j = 0; j < controlPointGrid.nVoxels(); j++)
                    cpgInit[j] = static_cast<double>(cpgInit[j]) + distr(gen);

                for (const bool approx : { true, false }) {
                    const std::string testName = std::to_string(dim) + "D " + geometry.name + (approx ? " approx" : " exact");

                    // Analytical gradient
                    NiftiImage refA(reference), floA(floating), cpgA(controlPointGrid);
                    unique_ptr<F3dContent> contentA{ new F3dContent(refA, floA, cpgA, nullptr, nullptr, nullptr, sizeof(double)) };
                    unique_ptr<Compute> computeA{ platformCpu.CreateCompute(*contentA) };
                    computeA->JacobianPenaltyTermGradient(weight, approx);
                    NiftiImage analytical = contentA->GetTransformationGradient();

                    // Numerical gradient via central finite differences on the value
                    NiftiImage refN(reference), floN(floating), cpgN(controlPointGrid);
                    unique_ptr<F3dContent> contentN{ new F3dContent(refN, floN, cpgN, nullptr, nullptr, nullptr, sizeof(double)) };
                    unique_ptr<Compute> computeN{ platformCpu.CreateCompute(*contentN) };
                    NiftiImage& liveCpg = contentN->GetControlPointGrid();
                    auto cpgPtr = liveCpg.data();

                    NiftiImage numerical(analytical, NiftiImage::Copy::ImageInfoAndAllocData);
                    auto numPtr = numerical.data();
                    for (size_t i = 0; i < liveCpg.nVoxels(); ++i) {
                        const double c = cpgPtr[i];
                        cpgPtr[i] = c + h;
                        const double ePlus = computeN->GetJacobianPenaltyTerm(approx);
                        cpgPtr[i] = c - h;
                        const double eMinus = computeN->GetJacobianPenaltyTerm(approx);
                        cpgPtr[i] = c;   // restore
                        numPtr[i] = static_cast<double>(weight) * (ePlus - eMinus) / (2 * h);
                    }

                    testCases.push_back({ testName, std::move(analytical), std::move(numerical) });
                }
            }
        }
    }
};

TEST_CASE_METHOD(JacobianPenaltyGradientFiniteDiffTest, "Jacobian Penalty Gradient Finite Difference", "[unit]") {
    for (auto&& testCase : testCases) {
        auto&& [testName, analytical, numerical] = testCase;

        SECTION(testName) {
            const auto anaPtr = analytical.data();
            const auto numPtr = numerical.data();

            double nn = 0, aa = 0, an = 0, maxAbs = 0, maxAbsDiff = 0;
            for (size_t i = 0; i < numerical.nVoxels(); ++i) {
                const double a = anaPtr[i], n = numPtr[i];
                nn += n * n; aa += a * a; an += a * n;
                maxAbs = std::max(maxAbs, std::abs(n));
                maxAbsDiff = std::max(maxAbsDiff, std::abs(a - n));
            }
            // Scale (least-squares ratio) and direction (cosine) are gated separately: a wrong voxel-to-mm
            // matrix shows up in the scale on isotropic grids and in the direction on anisotropic ones
            const double scale = an / nn;
            const double cosine = an / std::sqrt(aa * nn);

            NR_COUT << "  " << testName << ": scale = " << std::fixed << std::setprecision(6) << scale
                    << ", cos = " << cosine << ", max |analytical-numerical| = " << std::scientific << maxAbsDiff
                    << " (max |numerical| = " << maxAbs << ")" << std::endl;

            REQUIRE(maxAbs > 0);
            REQUIRE(std::abs(scale - 1.0) < 1e-3);
            REQUIRE(cosine > 0.99999);
            REQUIRE(maxAbsDiff <= 2e-3 * maxAbs);
        }
    }
}

class FoldingCorrectionDirectionTest {
protected:
    // name, number of moved nodes, smallest cosine where the gradient is measurable, largest |step - 0.2 mm|,
    // number of control points with a measurable gradient that did not move
    using TestCase = std::tuple<std::string, size_t, double, double, size_t>;
    inline static vector<TestCase> testCases;

    // Determinant of the spline derivatives with respect to the grid voxel indices at the grid position u,
    // with the cubic B-spline basis: the nodes floor(u)-1 .. floor(u)+2 contribute along each axis
    static double SplineDeterminant(const double *cpg, const int n[3], const size_t nodeNumber, const int dim, const double u[3]) {
        int first[3] = { 0, 0, 0 };
        double basis[3][4] = { { 1, 0, 0, 0 }, { 1, 0, 0, 0 }, { 1, 0, 0, 0 } };
        double derivative[3][4] = {};
        for (int a = 0; a < dim; a++) {
            const double f = std::floor(u[a]), t = u[a] - f;
            first[a] = static_cast<int>(f) - 1;
            basis[a][0] = (1 - t) * (1 - t) * (1 - t) / 6;
            basis[a][1] = (3 * t * t * t - 6 * t * t + 4) / 6;
            basis[a][2] = (-3 * t * t * t + 3 * t * t + 3 * t + 1) / 6;
            basis[a][3] = t * t * t / 6;
            derivative[a][0] = -(1 - t) * (1 - t) / 2;
            derivative[a][1] = (3 * t * t - 4 * t) / 2;
            derivative[a][2] = (-3 * t * t + 2 * t + 1) / 2;
            derivative[a][3] = t * t / 2;
        }
        double jac[3][3] = {};
        const int kMax = dim == 3 ? 4 : 1;
        for (int k = 0; k < kMax; k++) {
            for (int j = 0; j < 4; j++) {
                for (int i = 0; i < 4; i++) {
                    const size_t node = static_cast<size_t>(((first[2] + k) * n[1] + first[1] + j) * n[0] + first[0] + i);
                    const int idx[3] = { i, j, k };
                    for (int b = 0; b < dim; b++) {
                        double w = 1;
                        for (int a = 0; a < dim; a++)
                            w *= a == b ? derivative[a][idx[a]] : basis[a][idx[a]];
                        for (int c = 0; c < dim; c++)
                            jac[c][b] += w * cpg[node + static_cast<size_t>(c) * nodeNumber];
                    }
                }
            }
        }
        if (dim == 2) return jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
        return jac[0][0] * (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1]) -
               jac[0][1] * (jac[1][0] * jac[2][2] - jac[1][2] * jac[2][0]) +
               jac[0][2] * (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0]);
    }

public:
    FoldingCorrectionDirectionTest() {
        if (!testCases.empty())
            return;

        constexpr double h = 1e-6;
        Platform platformCpu(PlatformType::Cpu);

        for (const int dim : { 2, 3 }) {
            for (const Geometry& geometry : Geometries) {
                NiftiImage reference = MakeReference(dim, geometry);
                NiftiImage floating(reference);
                NiftiImage controlPointGrid = MakeGrid(reference, geometry);
                const int n[3] = { controlPointGrid->nx, controlPointGrid->ny, controlPointGrid->nz };
                const size_t nodeNumber = static_cast<size_t>(n[0]) * static_cast<size_t>(n[1]) * static_cast<size_t>(n[2]);
                // One control point is pushed past its neighbour along x, which folds the transformation around it
                double *cpg = static_cast<double*>(controlPointGrid->data);
                const size_t foldedNode = static_cast<size_t>((n[2] / 2 * n[1] + n[1] / 2) * n[0] + n[0] / 2);
                for (int c = 0; c < dim; c++) {
                    const double here = cpg[foldedNode + static_cast<size_t>(c) * nodeNumber];
                    const double next = cpg[foldedNode + 1 + static_cast<size_t>(c) * nodeNumber];
                    cpg[foldedNode + static_cast<size_t>(c) * nodeNumber] = here + 8 * (next - here);
                }
                // The determinants of the library are those of inv(A)·J, so their sign also depends on det(A)
                const mat44& gridSform = controlPointGrid->sform_code > 0 ? controlPointGrid->sto_xyz : controlPointGrid->qto_xyz;
                const double detA = dim == 2 ? gridSform.m[0][0] * gridSform.m[1][1] - gridSform.m[0][1] * gridSform.m[1][0] :
                                               nifti_mat33_determ(Mat44ToMat33(&gridSform));
                const mat44 voxelToGrid = ReferenceVoxelToGrid(reference, controlPointGrid);
                const double gridVoxelSpacing[3] = { controlPointGrid->dx / reference->dx, controlPointGrid->dy / reference->dy,
                                                     controlPointGrid->dz / reference->dz };

                for (const bool approx : { true, false }) {
                    const std::string testName = std::to_string(dim) + "D " + geometry.name + (approx ? " approx" : " exact");

                    // Grid positions where the determinants are evaluated: the interior control points when
                    // approximating, every reference voxel otherwise
                    vector<std::array<double, 3>> positions;
                    if (approx) {
                        for (int z = dim == 3 ? 1 : 0; z < (dim == 3 ? n[2] - 1 : 1); z++)
                            for (int y = 1; y < n[1] - 1; y++)
                                for (int x = 1; x < n[0] - 1; x++)
                                    positions.push_back({ double(x), double(y), double(z) });
                    } else {
                        for (int z = 0; z < reference->nz; z++)
                            for (int y = 0; y < reference->ny; y++)
                                for (int x = 0; x < reference->nx; x++) {
                                    // Placed as the library places them, voxels on a grid line included: by the
                                    // spacing on an aligned grid, by the single-precision header product otherwise
                                    std::array<double, 3> u{};
                                    if (controlPointGrid->num_ext > 0) {
                                        float voxel[3] = { float(x), float(y), float(z) }, grid[3];
                                        Mat44Mul(voxelToGrid, voxel, grid);
                                        for (int a = 0; a < dim; a++)
                                            u[static_cast<size_t>(a)] = grid[a];
                                    } else {
                                        const int voxel[3] = { x, y, z };
                                        for (int a = 0; a < dim; a++)
                                            u[static_cast<size_t>(a)] = voxel[a] / gridVoxelSpacing[a] + 1;
                                    }
                                    positions.push_back(u);
                                }
                    }
                    // Sum of the negative or zero determinants among the positions the node influences
                    auto foldedSum = [&](const double *grid, const int node[3]) {
                        double sum = 0;
                        for (auto&& u : positions) {
                            bool influenced = true;
                            for (int a = 0; a < dim; a++) {
                                const int first = static_cast<int>(std::floor(u[static_cast<size_t>(a)])) - 1;
                                influenced &= first <= node[a] && node[a] <= first + 3;
                            }
                            if (!influenced) continue;
                            const double det = SplineDeterminant(grid, n, nodeNumber, dim, u.data()) / detA;
                            sum += std::min(det, 0.);
                        }
                        return sum;
                    };

                    // Finite-difference gradient of that sum at every node, on the folded grid
                    vector<double> grid(cpg, cpg + static_cast<size_t>(dim) * nodeNumber);
                    vector<double> numerical(static_cast<size_t>(dim) * nodeNumber);
                    for (int z = 0; z < n[2]; z++) {
                        for (int y = 0; y < n[1]; y++) {
                            for (int x = 0; x < n[0]; x++) {
                                const int node[3] = { x, y, z };
                                const size_t index = static_cast<size_t>((z * n[1] + y) * n[0] + x);
                                for (int c = 0; c < dim; c++) {
                                    double& value = grid[index + static_cast<size_t>(c) * nodeNumber];
                                    const double original = value;
                                    value = original + h;
                                    const double plus = foldedSum(grid.data(), node);
                                    value = original - h;
                                    const double minus = foldedSum(grid.data(), node);
                                    value = original;
                                    numerical[index + static_cast<size_t>(c) * nodeNumber] = (plus - minus) / (2 * h);
                                }
                            }
                        }
                    }

                    // One folding-correction step
                    NiftiImage ref(reference), flo(floating), cpgCopy(controlPointGrid);
                    unique_ptr<F3dContent> content{ new F3dContent(ref, flo, cpgCopy, nullptr, nullptr, nullptr, sizeof(double)) };
                    unique_ptr<Compute> compute{ platformCpu.CreateCompute(*content) };
                    const double value = compute->CorrectFolding(approx);
                    REQUIRE(std::isnan(value));
                    const double *corrected = static_cast<double*>(content->GetControlPointGrid()->data);

                    // Every step is 0.2 mm whatever the size of the gradient, so a control point that only reaches
                    // a folded voxel at the edge of its support, with a weight close to zero, moves as far as any
                    // other. Its gradient is then below what the finite differences resolve, so the direction is
                    // checked where the gradient is measurable, and every such control point has to move
                    vector<double> step2(nodeNumber), grad2(nodeNumber), dot(nodeNumber);
                    double largest = 0;
                    for (size_t i = 0; i < nodeNumber; i++) {
                        for (int c = 0; c < dim; c++) {
                            const double step = corrected[i + static_cast<size_t>(c) * nodeNumber] - cpg[i + static_cast<size_t>(c) * nodeNumber];
                            const double grad = numerical[i + static_cast<size_t>(c) * nodeNumber];
                            step2[i] += step * step; grad2[i] += grad * grad; dot[i] += step * grad;
                        }
                        largest = std::max(largest, grad2[i]);
                    }
                    const double measurable = 1e-12 * largest;   // squared: 1e-6 of the largest gradient
                    size_t moved = 0, missed = 0;
                    double minCosine = 1, maxStepError = 0;
                    for (size_t i = 0; i < nodeNumber; i++) {
                        const bool hasMoved = step2[i] > 0;
                        if (grad2[i] > measurable) {
                            if (!hasMoved) missed++;
                            else minCosine = std::min(minCosine, dot[i] / std::sqrt(step2[i] * grad2[i]));
                        }
                        if (!hasMoved) continue;
                        moved++;
                        maxStepError = std::max(maxStepError, std::abs(std::sqrt(step2[i]) - 0.2));
                    }
                    testCases.push_back({ testName, moved, minCosine, maxStepError, missed });
                }
            }
        }
    }
};

TEST_CASE_METHOD(FoldingCorrectionDirectionTest, "Folding Correction Direction Finite Difference", "[unit]") {
    for (auto&& testCase : testCases) {
        auto&& [testName, moved, minCosine, maxStepError, missed] = testCase;

        SECTION(testName) {
            NR_COUT << "  " << testName << ": moved nodes = " << moved << ", min cos = " << std::fixed
                    << std::setprecision(7) << minCosine << ", max |step - 0.2 mm| = " << std::scientific
                    << maxStepError << ", missed = " << missed << std::endl;
            REQUIRE(moved > 0);
            REQUIRE(missed == 0);
            REQUIRE(minCosine > 0.9999);
            REQUIRE(maxStepError < 1e-6);
        }
    }
}
