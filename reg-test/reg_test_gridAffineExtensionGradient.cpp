// OpenCL is not supported for this test
#undef USE_OPENCL

#include "reg_test_common.h"

/*
    Similarity gradient of the control points of a grid that carries affine extensions, as reg_f3d
    -vel builds it from an input affine: the grid deforms a voxel x into ext[1] * S(ext[0] * x),
    S being the spline.

    The conversion from the voxel-based gradient to the control points is linear in that gradient, so
    it is checked against the functional it differentiates: E(grid) = sum over x of d(x) . T(x), with
    d(x) the voxel-based gradient expressed in millimetres (the floating image's world-to-voxel matrix,
    transposed, applied to it) and T the deformation computed from the grid by the CPU, the one the
    images are warped with. T is linear in the control points, so the finite differences of E are exact
    up to rounding and involve nothing of the conversion's implementation. The reference and floating
    images have anisotropic, rotated orientations, and the affine scales, shears and rotates, so a
    wrong extension (applied, inverted or transposed) or a kernel aligned with the reference image
    instead of the grid is visible.
*/

namespace {

NiftiImage MakeImage(const int dim, const float angle, const float spacing[3], const float origin[3]) {
    vector<NiftiImage::dim_t> dims(static_cast<size_t>(dim), 12);
    NiftiImage image(dims, NIFTI_TYPE_FLOAT32);
    const float c = cosf(angle), s = sinf(angle);
    mat44 sform;
    Mat44Eye(&sform);
    sform.m[0][0] = c * spacing[0]; sform.m[0][1] = -s * spacing[1];
    sform.m[1][0] = s * spacing[0]; sform.m[1][1] = c * spacing[1];
    if (dim == 3) sform.m[2][2] = spacing[2];
    for (int i = 0; i < 3; ++i) sform.m[i][3] = origin[i];
    setSform(image, sform);
    image->dx = image->pixdim[1] = spacing[0];
    image->dy = image->pixdim[2] = spacing[1];
    image->dz = image->pixdim[3] = dim == 3 ? spacing[2] : 1.f;
    return image;
}

mat44 MakeAffine(const int dim) {
    mat44 affine;
    Mat44Eye(&affine);
    affine.m[0][0] = 1.08f; affine.m[0][1] = 0.10f; affine.m[0][3] = 1.5f;
    affine.m[1][0] = -0.07f; affine.m[1][1] = 0.93f; affine.m[1][3] = -1.f;
    if (dim == 3) {
        affine.m[0][2] = -0.05f; affine.m[1][2] = 0.06f;
        affine.m[2][0] = 0.04f; affine.m[2][1] = -0.03f; affine.m[2][2] = 1.05f; affine.m[2][3] = 0.6f;
    }
    return affine;
}

// sum over x of d(x) . T(x), with T computed from the grid on the CPU
double Functional(const NiftiImage& grid, const NiftiImage& reference, const vector<double>& d, const int dim) {
    NiftiImage field = CreateDeformationField(reference);
    NiftiImage gridCopy(grid);
    reg_spline_getDeformationField(gridCopy, field, nullptr, false, true);
    const size_t voxelNumber = reference.nVoxels();
    const float *fieldPtr = static_cast<float*>(field->data);
    double sum = 0;
    for (int c = 0; c < dim; ++c)
        for (size_t v = 0; v < voxelNumber; ++v)
            sum += d[c * voxelNumber + v] * fieldPtr[c * voxelNumber + v];
    return sum;
}

} // namespace

TEST_CASE("Similarity gradient of a grid with affine extensions", "[unit]") {
    for (auto&& platformType : PlatformTypes) {
        for (const int dim : { 2, 3 }) {
            Platform platform(platformType);
            SECTION(std::to_string(dim) + "D " + platform.GetName()) {
                const float referenceSpacing[3] = { 1.4f, 0.8f, 1.9f }, referenceOrigin[3] = { 3.f, -2.f, 1.f };
                const float floatingSpacing[3] = { 0.9f, 1.3f, 1.1f }, floatingOrigin[3] = { -1.f, 2.5f, -0.5f };
                NiftiImage reference = MakeImage(dim, 0.3f, referenceSpacing, referenceOrigin);
                NiftiImage floating = MakeImage(dim, -0.2f, floatingSpacing, floatingOrigin);

                const mat44 affine = MakeAffine(dim);
                const float spacing[3] = { 2.5f * reference->dx, 2.5f * reference->dy, 2.5f * reference->dz };
                NiftiImage grid, backward;
                reg_createSymmetricControlPointGrids<float>(grid, backward, reference, floating, &affine, spacing);
                REQUIRE(grid->num_ext == 2);
                std::mt19937 gen(0);
                std::uniform_real_distribution<float> distr(-0.5f, 0.5f);
                float *gridPtr = static_cast<float*>(grid->data);
                for (size_t i = 0; i < grid.nVoxels(); ++i)
                    gridPtr[i] += distr(gen);

                unique_ptr<F3dContentCreator> creator{
                    dynamic_cast<F3dContentCreator*>(platform.CreateContentCreator(ContentType::F3d)) };
                NiftiImage referenceCopy(reference), floatingCopy(floating), gridCopy(grid);
                unique_ptr<F3dContent> content{ creator->Create(referenceCopy, floatingCopy, gridCopy) };
                unique_ptr<Compute> compute{ platform.CreateCompute(*content) };

                // Voxel-based gradient w, with respect to the floating voxel coordinates, and d = R^T w in mm
                NiftiImage& voxelGradient = content->F3dContent::GetVoxelBasedMeasureGradient();
                const size_t voxelNumber = reference.nVoxels();
                float *w = static_cast<float*>(voxelGradient->data);
                for (size_t i = 0; i < voxelGradient.nVoxels(); ++i)
                    w[i] = distr(gen);
                content->UpdateVoxelBasedMeasureGradient();
                const mat33 floatingIjk = Mat44ToMat33(&floating->sto_ijk);
                vector<double> d(static_cast<size_t>(dim) * voxelNumber, 0.);
                for (size_t v = 0; v < voxelNumber; ++v)
                    for (int c = 0; c < dim; ++c)
                        for (int r = 0; r < dim; ++r)
                            d[c * voxelNumber + v] += floatingIjk.m[r][c] * w[r * voxelNumber + v];

                compute->ConvolveVoxelBasedMeasureGradient(1.f);
                NiftiImage analytical(content->GetTransformationGradient(), NiftiImage::Copy::Image);
                const float *analyticalPtr = static_cast<float*>(analytical->data);

                // E is linear in the control points: a unit step gives its partial derivative
                const double base = Functional(grid, reference, d, dim);
                const size_t nodeNumber = grid.nVoxelsPerVolume();
                double nn = 0, aa = 0, an = 0, maxNumerical = 0, maxError = 0;
                for (int c = 0; c < dim; ++c) {
                    for (size_t n = 0; n < nodeNumber; ++n) {
                        const size_t i = c * nodeNumber + n;
                        const float original = gridPtr[i];
                        gridPtr[i] = original + 1.f;
                        const double numerical = Functional(grid, reference, d, dim) - base;
                        gridPtr[i] = original;
                        const double a = analyticalPtr[i];
                        nn += numerical * numerical; aa += a * a; an += a * numerical;
                        maxNumerical = std::max(maxNumerical, std::abs(numerical));
                        maxError = std::max(maxError, std::abs(a - numerical));
                    }
                }
                const double scale = an / nn, cosine = an / std::sqrt(aa * nn);
                NR_COUT << "  " << dim << "D " << platform.GetName() << ": scale = " << scale << ", cos = " << cosine
                        << ", max |analytical - numerical| = " << maxError << " (max |numerical| = " << maxNumerical << ")" << std::endl;
                REQUIRE(maxNumerical > 0);
                REQUIRE(std::abs(scale - 1) < 1e-4);
                REQUIRE(cosine > 0.99999);
                REQUIRE(maxError < 1e-4 * maxNumerical);
            }
        }
    }
}

TEST_CASE("Similarity gradient of a grid with affine extensions: direct calls", "[unit]") {
    // reg_voxelCentricToNodeCentricUnaligned called directly, as a library user would: without an
    // orientation it is the identity, double precision gives the single-precision result to rounding,
    // and images of different types are refused
    for (const int dim : { 2, 3 }) {
        SECTION(std::to_string(dim) + "D") {
            const float spacing3[3] = { 1.4f, 0.8f, 1.9f }, origin[3] = { 3.f, -2.f, 1.f };
            NiftiImage reference = MakeImage(dim, 0.3f, spacing3, origin);
            const mat44 affine = MakeAffine(dim);
            const float spacing[3] = { 2.5f * reference->dx, 2.5f * reference->dy, 2.5f * reference->dz };
            NiftiImage grid, backward;
            reg_createSymmetricControlPointGrids<float>(grid, backward, reference, reference, &affine, spacing);
            NiftiImage voxelGradient = CreateDeformationField(reference);
            std::mt19937 gen(0);
            std::uniform_real_distribution<float> distr(-1.f, 1.f);
            float *voxelPtr = static_cast<float*>(voxelGradient->data);
            for (size_t i = 0; i < voxelGradient.nVoxels(); ++i)
                voxelPtr[i] = distr(gen);

            NiftiImage withIdentity(grid, NiftiImage::Copy::ImageInfoAndAllocData);
            NiftiImage withNothing(grid, NiftiImage::Copy::ImageInfoAndAllocData);
            mat44 identity;
            Mat44Eye(&identity);
            reg_voxelCentricToNodeCentricUnaligned(withIdentity, voxelGradient, 0.5f, &identity);
            reg_voxelCentricToNodeCentricUnaligned(withNothing, voxelGradient, 0.5f, nullptr);
            const float *identityPtr = static_cast<float*>(withIdentity->data);
            const float *nothingPtr = static_cast<float*>(withNothing->data);
            double maxValue = 0;
            for (size_t i = 0; i < withIdentity.nVoxels(); ++i) {
                REQUIRE(identityPtr[i] == nothingPtr[i]);
                maxValue = std::max(maxValue, (double)std::abs(identityPtr[i]));
            }
            REQUIRE(maxValue > 0);

            NiftiImage gridDouble(withIdentity, NiftiImage::Copy::Image), voxelDouble(voxelGradient, NiftiImage::Copy::Image);
            gridDouble.changeDatatype(NIFTI_TYPE_FLOAT64);
            voxelDouble.changeDatatype(NIFTI_TYPE_FLOAT64);
            reg_voxelCentricToNodeCentricUnaligned(gridDouble, voxelDouble, 0.5f, &identity);
            const double *doublePtr = static_cast<double*>(gridDouble->data);
            double maxDifference = 0;
            for (size_t i = 0; i < gridDouble.nVoxels(); ++i)
                maxDifference = std::max(maxDifference, std::abs(doublePtr[i] - identityPtr[i]));
            REQUIRE(maxDifference < 1e-5 * maxValue);

            REQUIRE_THROWS(reg_voxelCentricToNodeCentricUnaligned(gridDouble, voxelGradient, 0.5f, &identity));
        }
    }
}
