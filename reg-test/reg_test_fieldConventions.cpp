// OpenCL is not supported for this test
#undef USE_OPENCL

#include "reg_test_common.h"
#include "_reg_ReadWriteMatrix.h"
#include "_reg_localTrans_jac.h"
#include <chrono>
#include <filesystem>
#include <fstream>

/*
    Dense-field operations and transformation conventions, checked against closed forms:
      - the double-precision deformation-field inversion (it used to fall through to an abort, and its
        initialisation read the double field as float);
      - the Jacobian determinant of a 2D deformation field (its 3x3 matrix lacked the unit z term, so
        the determinant was always 0);
      - the Jacobian of a velocity grid that carries the affine split around its exponentiation, as
        reg_f3d -vel builds it from an input affine (reg_jacobian -jac/-jacL/-jacM on such a grid);
      - the conversion of an FSL FLIRT matrix, whose scaled-voxel space flips x for images with a
        positive voxel-to-world determinant, for every combination of determinant signs.
*/

TEST_CASE("A double-precision deformation field is inverted", "[unit]") {
    NiftiImage reference({ 12, 12, 12 }, NIFTI_TYPE_FLOAT32);
    setIdentitySform(reference);
    NiftiImage field = CreateDeformationField(reference);
    mat44 shift;
    Mat44Eye(&shift);
    shift.m[0][3] = 0.5f;
    reg_affine_getDeformationField(&shift, field, false, nullptr);
    field.changeDatatype(NIFTI_TYPE_FLOAT64);
    NiftiImage inverse(field, NiftiImage::Copy::Image);

    REQUIRE_NOTHROW(reg_defFieldInvert(field, inverse, 1.0e-6f));

    // The inverse of +0.5 mm along x is -0.5 mm, away from the border where the look-up slides
    const size_t volume = inverse.nVoxelsPerVolume();
    const double *x = static_cast<double*>(inverse->data);
    for (int k = 2; k < 10; ++k)
        for (int j = 2; j < 10; ++j)
            for (int i = 2; i < 10; ++i) {
                const size_t index = (static_cast<size_t>(k) * 12 + j) * 12 + i;
                INFO("voxel (" << i << "," << j << "," << k << ")");
                REQUIRE(std::abs(x[index] - (i - 0.5)) < 1e-3);
                REQUIRE(std::abs(x[volume + index] - j) < 1e-3);
            }
}

TEST_CASE("The Jacobian determinant of a 2D deformation field", "[unit]") {
    // x -> (1.2 x, 0.9 y): determinant 1.08 everywhere
    NiftiImage reference({ 10, 10 }, NIFTI_TYPE_FLOAT32);
    setIdentitySform(reference);
    NiftiImage field = CreateDeformationField(reference);
    mat44 scaling;
    Mat44Eye(&scaling);
    scaling.m[0][0] = 1.2f;
    scaling.m[1][1] = 0.9f;
    reg_affine_getDeformationField(&scaling, field, false, nullptr);
    NiftiImage jacobian(reference, NiftiImage::Copy::ImageInfoAndAllocData);

    reg_defField_getJacobianMap(field, jacobian);

    const float *det = static_cast<float*>(jacobian->data);
    for (size_t i = 0; i < jacobian.nVoxels(); ++i) {
        INFO("voxel " << i);
        REQUIRE(std::abs(det[i] - 1.08f) < 1e-5f);
    }
}

TEST_CASE("The Jacobian of a velocity grid includes its affine extensions", "[unit]") {
    // reg_f3d -vel with an input affine A gives the grid the square root of A twice, as extensions: the
    // first is applied before the exponentiation and the second after it. With a zero velocity the
    // transformation is A itself, so every Jacobian matrix is A; with a velocity the Jacobian has to match
    // the one of the exponentiated dense field (reg_transform -def followed by reg_jacobian)
    NiftiImage reference({ 24, 24, 24 }, NIFTI_TYPE_FLOAT32);
    setAnisotropicSform(reference);
    mat44 affine;
    Mat44Eye(&affine);
    affine.m[0][0] = 1.06f; affine.m[0][1] = 0.08f; affine.m[0][2] = -0.04f; affine.m[0][3] = 2.f;
    affine.m[1][0] = -0.05f; affine.m[1][1] = 0.95f; affine.m[1][2] = 0.06f; affine.m[1][3] = -1.5f;
    affine.m[2][0] = 0.03f; affine.m[2][1] = -0.02f; affine.m[2][2] = 1.03f; affine.m[2][3] = 0.7f;
    const mat33 linear = Mat44ToMat33(&affine);
    const double affineDet = nifti_mat33_determ(linear);

    for (const float amplitude : { 0.f, 0.6f }) {
        DYNAMIC_SECTION("velocity amplitude " << amplitude << " mm") {
            const float spacing[3] = { 5 * reference->dx, 5 * reference->dy, 5 * reference->dz };
            NiftiImage grid, backward;
            reg_createSymmetricControlPointGrids<float>(grid, backward, reference, reference, &affine, spacing);
            REQUIRE(grid->num_ext == 2);
            grid->intent_p1 = SPLINE_VEL_GRID;
            grid->intent_p2 = 6;
            std::mt19937 gen(0);
            std::uniform_real_distribution<float> distr(-amplitude, amplitude);
            float *gridPtr = static_cast<float*>(grid->data);
            for (size_t i = 0; i < grid.nVoxels(); ++i)
                gridPtr[i] += distr(gen);

            const size_t voxelNumber = reference.nVoxels();
            vector<mat33> matrices(voxelNumber);
            reg_spline_GetJacobianMatFromVelocityGrid(matrices.data(), grid, reference);
            NiftiImage determinants(reference, NiftiImage::Copy::ImageInfoAndAllocData);
            reg_spline_GetJacobianDetFromVelocityGrid(determinants, grid);
            const float *det = static_cast<float*>(determinants->data);

            if (amplitude == 0) {
                double maxMatrixError = 0, maxDetError = 0;
                for (size_t v = 0; v < voxelNumber; ++v) {
                    for (int i = 0; i < 3; ++i)
                        for (int j = 0; j < 3; ++j)
                            maxMatrixError = std::max(maxMatrixError, (double)std::abs(matrices[v].m[i][j] - linear.m[i][j]));
                    maxDetError = std::max(maxDetError, std::abs(det[v] - affineDet));
                }
                NR_COUT << "  zero velocity: max |J - A| = " << maxMatrixError << ", max |det - det(A)| = " << maxDetError << std::endl;
                // The single-precision grid and field put the exponentiated transformation within about
                // 3e-4 of A, through either route; an affine left out or exponentiated is off by percents
                REQUIRE(maxMatrixError < 1e-3);
                REQUIRE(maxDetError < 1e-3);
            } else {
                // Dense route, away from the border where the field's finite differences are one-sided
                NiftiImage field = CreateDeformationField(reference);
                reg_spline_getDefFieldFromVelocityGrid(grid, field, false);
                NiftiImage denseDeterminants(reference, NiftiImage::Copy::ImageInfoAndAllocData);
                reg_defField_getJacobianMap(field, denseDeterminants);
                const float *dense = static_cast<float*>(denseDeterminants->data);
                vector<double> differences;
                double gridSum = 0, denseSum = 0;
                for (int z = 2; z < 22; ++z)
                    for (int y = 2; y < 22; ++y)
                        for (int x = 2; x < 22; ++x) {
                            const size_t v = (static_cast<size_t>(z) * 24 + y) * 24 + x;
                            differences.push_back(std::abs(det[v] - dense[v]));
                            gridSum += det[v]; denseSum += dense[v];
                        }
                std::sort(differences.begin(), differences.end());
                const double median = differences[differences.size() / 2];
                const double meanGrid = gridSum / differences.size(), meanDense = denseSum / differences.size();
                NR_COUT << "  velocity: mean det grid " << meanGrid << ", dense " << meanDense << ", det(A) " << affineDet
                        << ", median |difference| " << median << std::endl;
                REQUIRE(std::abs(meanGrid - meanDense) < 2e-3);
                REQUIRE(median < 5e-3);
            }
        }
    }
}

namespace {

mat44 ToMat44(const double m[4][4]) {
    mat44 out;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            out.m[i][j] = static_cast<float>(m[i][j]);
    return out;
}

// An image header with the given voxel spacing; a radiological (negative-determinant) image stores x
// from right to left
NiftiImage MakeHeader(const vector<NiftiImage::dim_t>& dims, const float spacing[3], const bool radiological) {
    NiftiImage image(dims, NIFTI_TYPE_FLOAT32);
    mat44 sform;
    Mat44Eye(&sform);
    for (int c = 0; c < 3; ++c) sform.m[c][c] = spacing[c];
    if (radiological) {
        sform.m[0][0] = -spacing[0];
        sform.m[0][3] = (dims[0] - 1) * spacing[0];
    }
    sform.m[0][3] += 3.f;
    sform.m[1][3] -= 2.f;
    sform.m[2][3] += 5.f;
    image->sform_code = 1;
    image->sto_xyz = sform;
    image->sto_ijk = nifti_mat44_inverse(sform);
    image->qform_code = 0;
    for (int c = 0; c < 3; ++c) image->pixdim[c + 1] = spacing[c];
    image->dx = spacing[0];
    image->dy = spacing[1];
    image->dz = spacing[2];
    return image;
}

// FSL's scaled-voxel matrix: diag(spacing), with x flipped when the voxel-to-world determinant is positive
mat44 FslScaledVoxel(const NiftiImage& image) {
    mat44 scaled;
    Mat44Eye(&scaled);
    for (int c = 0; c < 3; ++c) scaled.m[c][c] = image->pixdim[c + 1];
    const mat33 orientation = Mat44ToMat33(&image->sto_xyz);
    if (nifti_mat33_determ(orientation) > 0) {
        mat44 flip;
        Mat44Eye(&flip);
        flip.m[0][0] = -1;
        flip.m[0][3] = static_cast<float>(image->nx - 1);
        scaled = scaled * flip;
    }
    return scaled;
}

} // namespace

TEST_CASE("A FLIRT matrix is converted for every combination of orientations", "[unit]") {
    // A known NiftyReg affine (floating world = A * reference world) is written as the FLIRT matrix
    // M = S_ref * ref_vox2world^-1 * A^-1 * flo_vox2world * S_flo^-1, which must convert back to A
    const double rotation = 0.2;
    const double aValues[4][4] = { { 1.1 * std::cos(rotation), -0.95 * std::sin(rotation), 0, 4 },
                                   { 1.1 * std::sin(rotation), 0.95 * std::cos(rotation), 0, -3 },
                                   { 0, 0, 1.05, 2 },
                                   { 0, 0, 0, 1 } };
    const mat44 a = ToMat44(aValues);
    const float referenceSpacing[3] = { 1.f, 1.2f, 1.5f }, floatingSpacing[3] = { 1.1f, 1.f, 1.3f };

    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path dir = std::filesystem::temp_directory_path() /
        ("niftyreg_flirt_" + std::to_string(stamp) + "_" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);
    for (const bool referenceRadiological : { true, false })
        for (const bool floatingRadiological : { true, false }) {
            SECTION(std::string("reference ") + (referenceRadiological ? "radiological" : "neurological") +
                    ", floating " + (floatingRadiological ? "radiological" : "neurological")) {
                NiftiImage reference = MakeHeader({ 30, 28, 26 }, referenceSpacing, referenceRadiological);
                NiftiImage floating = MakeHeader({ 32, 30, 24 }, floatingSpacing, floatingRadiological);
                const mat44 flirt = FslScaledVoxel(reference) * nifti_mat44_inverse(reference->sto_xyz) *
                                    nifti_mat44_inverse(a) * floating->sto_xyz *
                                    nifti_mat44_inverse(FslScaledVoxel(floating));
                const std::string file = (dir / "flirt.mat").string();
                {
                    std::ofstream out(file);
                    out.precision(10);
                    for (int i = 0; i < 4; ++i)
                        out << flirt.m[i][0] << " " << flirt.m[i][1] << " " << flirt.m[i][2] << " " << flirt.m[i][3] << "\n";
                }
                mat44 converted;
                reg_tool_ReadAffineFile(&converted, reference, floating, const_cast<char*>(file.c_str()), true);
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j) {
                        INFO("element " << i << "," << j);
                        REQUIRE(std::abs(converted.m[i][j] - a.m[i][j]) < 1e-3f);
                    }
            }
        }
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
}
