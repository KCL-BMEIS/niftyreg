/*
 *  CudaLocalTransformationKernels.cu
 *
 *
 *  Created by Marc Modat on 24/03/2009.
 *  Copyright (c) 2009-2018, University College London
 *  Copyright (c) 2018, NiftyReg Developers.
 *  All rights reserved.
 *  See the LICENSE.txt file in the nifty_reg root folder
 *
 */

#include "CudaCommon.hpp"

/* *************************************************************** */
namespace NiftyReg::Cuda {
/* *************************************************************** */
__device__ __inline__ mat33 Mat33Inverse(const mat33 r) {
    /*  INPUT MATRIX:  */
    const double r11 = r.m[0][0]; const double r12 = r.m[0][1]; const double r13 = r.m[0][2];  /* [ r11 r12 r13 ] */
    const double r21 = r.m[1][0]; const double r22 = r.m[1][1]; const double r23 = r.m[1][2];  /* [ r21 r22 r23 ] */
    const double r31 = r.m[2][0]; const double r32 = r.m[2][1]; const double r33 = r.m[2][2];  /* [ r31 r32 r33 ] */

    double deti = (r11 * r22 * r33 - r11 * r32 * r23 - r21 * r12 * r33 +
                   r21 * r32 * r13 + r31 * r12 * r23 - r31 * r22 * r13);

    if (deti != 0.0) deti = 1.0 / deti;

    mat33 q;
    q.m[0][0] = float(deti * (r22 * r33 - r32 * r23));
    q.m[0][1] = float(deti * (-r12 * r33 + r32 * r13));
    q.m[0][2] = float(deti * (r12 * r23 - r22 * r13));

    q.m[1][0] = float(deti * (-r21 * r33 + r31 * r23));
    q.m[1][1] = float(deti * (r11 * r33 - r31 * r13));
    q.m[1][2] = float(deti * (-r11 * r23 + r21 * r13));

    q.m[2][0] = float(deti * (r21 * r32 - r31 * r22));
    q.m[2][1] = float(deti * (-r11 * r32 + r31 * r12));
    q.m[2][2] = float(deti * (r11 * r22 - r21 * r12));

    return q;
}
/* *************************************************************** */
__device__ __inline__ float Mat33Determ(const mat33 r) {
    /*  INPUT MATRIX:  */
    const double r11 = r.m[0][0]; const double r12 = r.m[0][1]; const double r13 = r.m[0][2];  /* [ r11 r12 r13 ] */
    const double r21 = r.m[1][0]; const double r22 = r.m[1][1]; const double r23 = r.m[1][2];  /* [ r21 r22 r23 ] */
    const double r31 = r.m[2][0]; const double r32 = r.m[2][1]; const double r33 = r.m[2][2];  /* [ r31 r32 r33 ] */

    return float(r11 * r22 * r33 - r11 * r32 * r23 - r21 * r12 * r33 +
                 r21 * r32 * r13 + r31 * r12 * r23 - r31 * r22 * r13);
}
/* *************************************************************** */
__device__ __inline__ float Mat33RowNorm(const mat33 a) {
    // Row sums accumulated in double (fabs on double) to match the CPU
    float r1 = static_cast<float>(fabs(static_cast<double>(a.m[0][0])) + fabs(static_cast<double>(a.m[0][1])) + fabs(static_cast<double>(a.m[0][2])));
    const float r2 = static_cast<float>(fabs(static_cast<double>(a.m[1][0])) + fabs(static_cast<double>(a.m[1][1])) + fabs(static_cast<double>(a.m[1][2])));
    const float r3 = static_cast<float>(fabs(static_cast<double>(a.m[2][0])) + fabs(static_cast<double>(a.m[2][1])) + fabs(static_cast<double>(a.m[2][2])));
    if (r1 < r2) r1 = r2;
    if (r1 < r3) r1 = r3;
    return r1;
}
/* *************************************************************** */
__device__ __inline__ float Mat33ColNorm(const mat33 a) {
    // Column sums accumulated in double (fabs on double) to match the CPU
    float r1 = static_cast<float>(fabs(static_cast<double>(a.m[0][0])) + fabs(static_cast<double>(a.m[1][0])) + fabs(static_cast<double>(a.m[2][0])));
    const float r2 = static_cast<float>(fabs(static_cast<double>(a.m[0][1])) + fabs(static_cast<double>(a.m[1][1])) + fabs(static_cast<double>(a.m[2][1])));
    const float r3 = static_cast<float>(fabs(static_cast<double>(a.m[0][2])) + fabs(static_cast<double>(a.m[1][2])) + fabs(static_cast<double>(a.m[2][2])));
    if (r1 < r2) r1 = r2;
    if (r1 < r3) r1 = r3;
    return r1;
}
/* *************************************************************** */
// Single-precision 3x3 multiply matching the CPU oracle nifti_mat33_mul bit-for-bit
__device__ __inline__ mat33 NiftiMat33Mul(const mat33 a, const mat33 b) {
    mat33 c;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            c.m[i][j] = a.m[i][0] * b.m[0][j] + a.m[i][1] * b.m[1][j] + a.m[i][2] * b.m[2][j];
    return c;
}
/* *************************************************************** */
__device__ __inline__ mat33 Mat33Polar(mat33 x) {
    // Force matrix to be nonsingular
    float gam = Mat33Determ(x);
    while (gam == 0.0) {        // Perturb matrix
        gam = static_cast<float>(0.00001 * (0.001 + Mat33RowNorm(x)));
        x.m[0][0] += gam; x.m[1][1] += gam; x.m[2][2] += gam;
        gam = Mat33Determ(x);
    }

    mat33 z;
    float gmi, dif = 1.0f;
    int k = 0;
    while (1) {
        const mat33 y = Mat33Inverse(x);
        if (dif > 0.3) {     // Far from convergence
            const float alp = static_cast<float>(sqrt(static_cast<double>(Mat33RowNorm(x) * Mat33ColNorm(x))));
            const float bet = static_cast<float>(sqrt(static_cast<double>(Mat33RowNorm(y) * Mat33ColNorm(y))));
            gam = static_cast<float>(sqrt(static_cast<double>(bet / alp)));
            gmi = static_cast<float>(1.0 / gam);
        } else {
            gam = gmi = 1.0f;  // Close to convergence
        }
        z.m[0][0] = 0.5f * (gam * x.m[0][0] + gmi * y.m[0][0]);
        z.m[0][1] = 0.5f * (gam * x.m[0][1] + gmi * y.m[1][0]);
        z.m[0][2] = 0.5f * (gam * x.m[0][2] + gmi * y.m[2][0]);
        z.m[1][0] = 0.5f * (gam * x.m[1][0] + gmi * y.m[0][1]);
        z.m[1][1] = 0.5f * (gam * x.m[1][1] + gmi * y.m[1][1]);
        z.m[1][2] = 0.5f * (gam * x.m[1][2] + gmi * y.m[2][1]);
        z.m[2][0] = 0.5f * (gam * x.m[2][0] + gmi * y.m[0][2]);
        z.m[2][1] = 0.5f * (gam * x.m[2][1] + gmi * y.m[1][2]);
        z.m[2][2] = 0.5f * (gam * x.m[2][2] + gmi * y.m[2][2]);

        dif = (fabs(z.m[0][0] - x.m[0][0]) + fabs(z.m[0][1] - x.m[0][1]) +
               fabs(z.m[0][2] - x.m[0][2]) + fabs(z.m[1][0] - x.m[1][0]) +
               fabs(z.m[1][1] - x.m[1][1]) + fabs(z.m[1][2] - x.m[1][2]) +
               fabs(z.m[2][0] - x.m[2][0]) + fabs(z.m[2][1] - x.m[2][1]) +
               fabs(z.m[2][2] - x.m[2][2]));

        k = k + 1;
        if (k > 100 || dif < 3.e-6) break;  // Convergence or exhaustion
        x = z;
    }

    return z;
}
/* *************************************************************** */
template<bool bspline>
__device__ __inline__ void GetBasisSplineValues(const float basis, float *values) {
    const float ff = Square(basis);
    const float fff = ff * basis;
    const float mf = 1.f - basis;
    values[0] = Cube(mf) / 6.f;
    values[1] = (3.f * fff - 6.f * ff + 4.f) / 6.f;
    values[2] = (-3.f * fff + 3.f * ff + 3.f * basis + 1.f) / 6.f;
    values[3] = fff / 6.f;
}
/* *************************************************************** */
template<>
__device__ __inline__ void GetBasisSplineValues<false>(const float basis, float *values) {
    const float ff = Square(basis);
    values[0] = (basis * ((2.f - basis) * basis - 1.f)) / 2.f;
    values[1] = (ff * (3.f * basis - 5.f) + 2.f) / 2.f;
    values[2] = (basis * ((4.f - 3.f * basis) * basis + 1.f)) / 2.f;
    values[3] = (basis - 1.f) * ff / 2.f;
}
/* *************************************************************** */
__device__ __inline__ void GetFirstBSplineValues(const float basis, float *values, float *first) {
    GetBasisSplineValues<true>(basis, values);
    first[3] = Square(basis) / 2.f;
    first[0] = basis - 0.5f - first[3];
    first[2] = 1.f + first[0] - 2.f * first[3];
    first[1] = -first[0] - first[2] - first[3];
}
/* *************************************************************** */
__device__ void GetBSplineBasisValue(const float basis, const int index, float *value, float *first) {
    switch (index) {
    case 0:
        *value = (1.f - basis) * (1.f - basis) * (1.f - basis) / 6.f;
        *first = (2.f * basis - basis * basis - 1.f) / 2.f;
        break;
    case 1:
        *value = (3.f * basis * basis * basis - 6.f * basis * basis + 4.f) / 6.f;
        *first = (3.f * basis * basis - 4.f * basis) / 2.f;
        break;
    case 2:
        *value = (3.f * basis * basis - 3.f * basis * basis * basis + 3.f * basis + 1.f) / 6.f;
        *first = (2.f * basis - 3.f * basis * basis + 1.f) / 2.f;
        break;
    case 3:
        *value = basis * basis * basis / 6.f;
        *first = basis * basis / 2.f;
        break;
    default:
        *value = 0.f;
        *first = 0.f;
        break;
    }
}
/* *************************************************************** */
__device__ void GetFirstDerivativeBasisValues2D(const int index, float *xBasis, float *yBasis) {
    switch (index) {
    case 0: xBasis[0] = -0.0833333f; yBasis[0] = -0.0833333f; break;
    case 1: xBasis[1] = 0.f; yBasis[1] = -0.333333f; break;
    case 2: xBasis[2] = 0.0833333f; yBasis[2] = -0.0833333f; break;
    case 3: xBasis[3] = -0.333333f; yBasis[3] = 0.f; break;
    case 4: xBasis[4] = 0.f; yBasis[4] = 0.f; break;
    case 5: xBasis[5] = 0.333333f; yBasis[5] = 0.f; break;
    case 6: xBasis[6] = -0.0833333f; yBasis[6] = 0.0833333f; break;
    case 7: xBasis[7] = 0.f; yBasis[7] = 0.333333f; break;
    case 8: xBasis[8] = 0.0833333f; yBasis[8] = 0.0833333f; break;
    }
}
/* *************************************************************** */
__device__ void GetFirstDerivativeBasisValues3D(const int index, float *xBasis, float *yBasis, float *zBasis) {
    switch (index) {
    case 0: xBasis[0] = -0.013889f; yBasis[0] = -0.013889f; zBasis[0] = -0.013889f; break;
    case 1: xBasis[1] = 0.000000f; yBasis[1] = -0.055556f; zBasis[1] = -0.055556f; break;
    case 2: xBasis[2] = 0.013889f; yBasis[2] = -0.013889f; zBasis[2] = -0.013889f; break;
    case 3: xBasis[3] = -0.055556f; yBasis[3] = 0.000000f; zBasis[3] = -0.055556f; break;
    case 4: xBasis[4] = 0.000000f; yBasis[4] = 0.000000f; zBasis[4] = -0.222222f; break;
    case 5: xBasis[5] = 0.055556f; yBasis[5] = 0.000000f; zBasis[5] = -0.055556f; break;
    case 6: xBasis[6] = -0.013889f; yBasis[6] = 0.013889f; zBasis[6] = -0.013889f; break;
    case 7: xBasis[7] = 0.000000f; yBasis[7] = 0.055556f; zBasis[7] = -0.055556f; break;
    case 8: xBasis[8] = 0.013889f; yBasis[8] = 0.013889f; zBasis[8] = -0.013889f; break;
    case 9: xBasis[9] = -0.055556f; yBasis[9] = -0.055556f; zBasis[9] = 0.000000f; break;
    case 10: xBasis[10] = 0.000000f; yBasis[10] = -0.222222f; zBasis[10] = 0.000000f; break;
    case 11: xBasis[11] = 0.055556f; yBasis[11] = -0.055556f; zBasis[11] = 0.000000f; break;
    case 12: xBasis[12] = -0.222222f; yBasis[12] = 0.000000f; zBasis[12] = 0.000000f; break;
    case 13: xBasis[13] = 0.000000f; yBasis[13] = 0.000000f; zBasis[13] = 0.000000f; break;
    case 14: xBasis[14] = 0.222222f; yBasis[14] = 0.000000f; zBasis[14] = 0.000000f; break;
    case 15: xBasis[15] = -0.055556f; yBasis[15] = 0.055556f; zBasis[15] = 0.000000f; break;
    case 16: xBasis[16] = 0.000000f; yBasis[16] = 0.222222f; zBasis[16] = 0.000000f; break;
    case 17: xBasis[17] = 0.055556f; yBasis[17] = 0.055556f; zBasis[17] = 0.000000f; break;
    case 18: xBasis[18] = -0.013889f; yBasis[18] = -0.013889f; zBasis[18] = 0.013889f; break;
    case 19: xBasis[19] = 0.000000f; yBasis[19] = -0.055556f; zBasis[19] = 0.055556f; break;
    case 20: xBasis[20] = 0.013889f; yBasis[20] = -0.013889f; zBasis[20] = 0.013889f; break;
    case 21: xBasis[21] = -0.055556f; yBasis[21] = 0.000000f; zBasis[21] = 0.055556f; break;
    case 22: xBasis[22] = 0.000000f; yBasis[22] = 0.000000f; zBasis[22] = 0.222222f; break;
    case 23: xBasis[23] = 0.055556f; yBasis[23] = 0.000000f; zBasis[23] = 0.055556f; break;
    case 24: xBasis[24] = -0.013889f; yBasis[24] = 0.013889f; zBasis[24] = 0.013889f; break;
    case 25: xBasis[25] = 0.000000f; yBasis[25] = 0.055556f; zBasis[25] = 0.055556f; break;
    case 26: xBasis[26] = 0.013889f; yBasis[26] = 0.013889f; zBasis[26] = 0.013889f; break;
    }
}
/* *************************************************************** */
__device__ float4 GetSlidedValues(int x, int y,
                                  cudaTextureObject_t deformationFieldTexture,
                                  const int3& referenceImageDims,
                                  const mat44& affineMatrix) {
    int newX = x;
    if (x < 0)
        newX = 0;
    else if (x >= referenceImageDims.x)
        newX = referenceImageDims.x - 1;

    int newY = y;
    if (y < 0)
        newY = 0;
    else if (y >= referenceImageDims.y)
        newY = referenceImageDims.y - 1;

    x -= newX;
    y -= newY;
    const float4 slidedValues = make_float4(x * affineMatrix.m[0][0] + y * affineMatrix.m[0][1],
                                            x * affineMatrix.m[1][0] + y * affineMatrix.m[1][1],
                                            0.f, 0.f);
    return slidedValues + tex1Dfetch<float4>(deformationFieldTexture, newY * referenceImageDims.x + newX);
}
/* *************************************************************** */
__device__ float4 GetSlidedValues(int x, int y, int z,
                                  cudaTextureObject_t deformationFieldTexture,
                                  const int3& referenceImageDims,
                                  const mat44& affineMatrix) {
    int newX = x;
    if (x < 0)
        newX = 0;
    else if (x >= referenceImageDims.x)
        newX = referenceImageDims.x - 1;

    int newY = y;
    if (y < 0)
        newY = 0;
    else if (y >= referenceImageDims.y)
        newY = referenceImageDims.y - 1;

    int newZ = z;
    if (z < 0)
        newZ = 0;
    else if (z >= referenceImageDims.z)
        newZ = referenceImageDims.z - 1;

    x -= newX;
    y -= newY;
    z -= newZ;
    const float4 slidedValues = make_float4(x * affineMatrix.m[0][0] + y * affineMatrix.m[0][1] + z * affineMatrix.m[0][2],
                                            x * affineMatrix.m[1][0] + y * affineMatrix.m[1][1] + z * affineMatrix.m[1][2],
                                            x * affineMatrix.m[2][0] + y * affineMatrix.m[2][1] + z * affineMatrix.m[2][2],
                                            0.f);
    return slidedValues + tex1Dfetch<float4>(deformationFieldTexture, (newZ * referenceImageDims.y + newY) * referenceImageDims.x + newX);
}
/* *************************************************************** */
/* *************************************************************** */
// Control point grid extrapolation lying outside the grid: the index is clamped into the grid and
// the value shifted by the clamped-away offset, converted to real-world units.
__device__ static float4 GetSlidedGridValue(const int x, const int y, const int z,
                                            cudaTextureObject_t controlPointTexture,
                                            const int3& cppDims,
                                            const mat44& voxelToReal) {
    const int newX = x < 0 ? 0 : (x >= cppDims.x ? cppDims.x - 1 : x);
    const int newY = y < 0 ? 0 : (y >= cppDims.y ? cppDims.y - 1 : y);
    const int newZ = z < 0 ? 0 : (z >= cppDims.z ? cppDims.z - 1 : z);
    const int shiftX = x - newX, shiftY = y - newY, shiftZ = z - newZ;
    float4 value = tex1Dfetch<float4>(controlPointTexture, (newZ * cppDims.y + newY) * cppDims.x + newX);
    value.x += shiftX * voxelToReal.m[0][0] + shiftY * voxelToReal.m[0][1] + shiftZ * voxelToReal.m[0][2];
    value.y += shiftX * voxelToReal.m[1][0] + shiftY * voxelToReal.m[1][1] + shiftZ * voxelToReal.m[1][2];
    value.z += shiftX * voxelToReal.m[2][0] + shiftY * voxelToReal.m[2][1] + shiftZ * voxelToReal.m[2][2];
    return value;
}
/* *************************************************************** */
__device__ static float4 GetSlidedGridValue(const int x, const int y,
                                            cudaTextureObject_t controlPointTexture,
                                            const int3& cppDims,
                                            const mat44& voxelToReal) {
    const int newX = x < 0 ? 0 : (x >= cppDims.x ? cppDims.x - 1 : x);
    const int newY = y < 0 ? 0 : (y >= cppDims.y ? cppDims.y - 1 : y);
    const int shiftX = x - newX, shiftY = y - newY;
    float4 value = tex1Dfetch<float4>(controlPointTexture, newY * cppDims.x + newX);
    value.x += shiftX * voxelToReal.m[0][0] + shiftY * voxelToReal.m[0][1];
    value.y += shiftX * voxelToReal.m[1][0] + shiftY * voxelToReal.m[1][1];
    return value;
}
/* *************************************************************** */
template<bool composition, bool bspline>
__device__ void GetDeformationField3d(float4 *deformationField,
                                      cudaTextureObject_t controlPointTexture,
                                      const mat44 *realToVoxel,
                                      const mat44 *voxelToReal,
                                      const int3 referenceImageDims,
                                      const int3 controlPointImageDims,
                                      const float3 controlPointVoxelSpacing,
                                      const int index) {
    int3 nodePre;
    float3 basis;

    if constexpr (composition) { // Composition of deformation fields
        // The previous position at the current pixel position is read
        const float4 node = deformationField[index];

        // From real to pixel position in the CPP
        const float xVoxel = (realToVoxel->m[0][0] * node.x +
                              realToVoxel->m[0][1] * node.y +
                              realToVoxel->m[0][2] * node.z +
                              realToVoxel->m[0][3]);
        const float yVoxel = (realToVoxel->m[1][0] * node.x +
                              realToVoxel->m[1][1] * node.y +
                              realToVoxel->m[1][2] * node.z +
                              realToVoxel->m[1][3]);
        const float zVoxel = (realToVoxel->m[2][0] * node.x +
                              realToVoxel->m[2][1] * node.y +
                              realToVoxel->m[2][2] * node.z +
                              realToVoxel->m[2][3]);

        nodePre = { Floor<int>(xVoxel), Floor<int>(yVoxel), Floor<int>(zVoxel) };
        basis = { xVoxel - float(nodePre.x--), yVoxel - float(nodePre.y--), zVoxel - float(nodePre.z--) };
        // Rounding-error clamp
        if (basis.x < 0) basis.x = 0;
        if (basis.y < 0) basis.y = 0;
        if (basis.z < 0) basis.z = 0;
    } else { // starting deformation field is blank - !composition
        const auto [x, y, z] = IndexToDims<true>(index, referenceImageDims);
        // The "nearest previous" node is determined [0,0,0]
        const float xVoxel = float(x) / controlPointVoxelSpacing.x;
        const float yVoxel = float(y) / controlPointVoxelSpacing.y;
        const float zVoxel = float(z) / controlPointVoxelSpacing.z;
        nodePre = { int(xVoxel), int(yVoxel), int(zVoxel) };
        basis = { xVoxel - float(nodePre.x), yVoxel - float(nodePre.y), zVoxel - float(nodePre.z) };
    }

    // Basis values
    float xBasis[4], yBasis[4], zBasis[4];
    GetBasisSplineValues<bspline>(basis.x, xBasis);
    GetBasisSplineValues<bspline>(basis.y, yBasis);
    GetBasisSplineValues<bspline>(basis.z, zBasis);

    float4 displacement{};
    if constexpr (composition) {
        for (char c = 0; c < 4; c++) {
            const int z = nodePre.z + c;
            bool out = !(z > -1 && z < controlPointImageDims.z);
            for (char b = 0; b < 4; b++) {
                const int y = nodePre.y + b;
                if (out || !(y > -1 && y < controlPointImageDims.y)) out = true;
                const float basisY = yBasis[b];
                const float basisZ = zBasis[c];
                for (char a = 0; a < 4; a++) {
                    const int x = nodePre.x + a;
                    const float4 nodeCoeff = !out && x > -1 && x < controlPointImageDims.x ?
                        tex1Dfetch<float4>(controlPointTexture,
                                           (z * controlPointImageDims.y + y) * controlPointImageDims.x + x) :
                        GetSlidedGridValue(x, y, z, controlPointTexture, controlPointImageDims, *voxelToReal);
                    const float xyzBasis = xBasis[a] * basisY * basisZ;
                    displacement.x += xyzBasis * nodeCoeff.x;
                    displacement.y += xyzBasis * nodeCoeff.y;
                    displacement.z += xyzBasis * nodeCoeff.z;
                }
            }
        }
    } else {
        for (char c = 0; c < 4; c++) {
            int indexYZ = ((nodePre.z + c) * controlPointImageDims.y + nodePre.y) * controlPointImageDims.x;
            const float basisZ = zBasis[c];
            for (char b = 0; b < 4; b++, indexYZ += controlPointImageDims.x) {
                int indexXYZ = indexYZ + nodePre.x;
                const float basisYZ = yBasis[b] * basisZ;
                for (char a = 0; a < 4; a++, indexXYZ++) {
                    const float4 nodeCoeff = tex1Dfetch<float4>(controlPointTexture, indexXYZ);
                    const float xyzBasis = xBasis[a] * basisYZ;
                    displacement.x += xyzBasis * nodeCoeff.x;
                    displacement.y += xyzBasis * nodeCoeff.y;
                    displacement.z += xyzBasis * nodeCoeff.z;
                }
            }
        }
    }
    deformationField[index] = displacement;
}
/* *************************************************************** */
template<bool composition, bool bspline>
__device__ void GetDeformationField2d(float4 *deformationField,
                                      cudaTextureObject_t controlPointTexture,
                                      const mat44 *realToVoxel,
                                      const mat44 *voxelToReal,
                                      const int3 referenceImageDims,
                                      const int3 controlPointImageDims,
                                      const float3 controlPointVoxelSpacing,
                                      const int index) {
    int2 nodePre;
    float2 basis;

    if constexpr (composition) { // Composition of deformation fields
        // The previous position at the current pixel position is read
        const float4 node = deformationField[index];

        // From real to pixel position in the CPP
        const float xVoxel = (realToVoxel->m[0][0] * node.x +
                              realToVoxel->m[0][1] * node.y +
                              realToVoxel->m[0][3]);
        const float yVoxel = (realToVoxel->m[1][0] * node.x +
                              realToVoxel->m[1][1] * node.y +
                              realToVoxel->m[1][3]);

        nodePre = { Floor<int>(xVoxel), Floor<int>(yVoxel) };
        basis = { xVoxel - float(nodePre.x--), yVoxel - float(nodePre.y--) };
        // Rounding-error clamp
        if (basis.x < 0) basis.x = 0;
        if (basis.y < 0) basis.y = 0;
    } else { // starting deformation field is blank - !composition
        const auto [x, y, z] = IndexToDims<false>(index, referenceImageDims);
        // The "nearest previous" node is determined [0,0,0]
        const float xVoxel = float(x) / controlPointVoxelSpacing.x;
        const float yVoxel = float(y) / controlPointVoxelSpacing.y;
        nodePre = { int(xVoxel), int(yVoxel) };
        basis = { xVoxel - float(nodePre.x), yVoxel - float(nodePre.y) };
    }

    // Basis values
    float xBasis[4], yBasis[4];
    GetBasisSplineValues<bspline>(basis.x, xBasis);
    GetBasisSplineValues<bspline>(basis.y, yBasis);

    float4 displacement{};
    if constexpr (composition) {
        for (char b = 0; b < 4; b++) {
            const int y = nodePre.y + b;
            const bool out = !(y > -1 && y < controlPointImageDims.y);
            const float basisY = yBasis[b];
            for (char a = 0; a < 4; a++) {
                const int x = nodePre.x + a;
                const float4 nodeCoeff = !out && x > -1 && x < controlPointImageDims.x ?
                    tex1Dfetch<float4>(controlPointTexture, y * controlPointImageDims.x + x) :
                    GetSlidedGridValue(x, y, controlPointTexture, controlPointImageDims, *voxelToReal);
                const float xyBasis = xBasis[a] * basisY;
                displacement.x += xyBasis * nodeCoeff.x;
                displacement.y += xyBasis * nodeCoeff.y;
            }
        }
    } else {
        for (char b = 0; b < 4; b++) {
            int idx = (nodePre.y + b) * controlPointImageDims.x + nodePre.x;
            const float basis = yBasis[b];
            for (char a = 0; a < 4; a++, idx++) {
                const float4 nodeCoeff = tex1Dfetch<float4>(controlPointTexture, idx);
                const float xyBasis = xBasis[a] * basis;
                displacement.x += xyBasis * nodeCoeff.x;
                displacement.y += xyBasis * nodeCoeff.y;
            }
        }
    }
    deformationField[index] = displacement;
}
/* *************************************************************** */
__global__ void GetApproxJacobianValues2d(float *jacobianMatrices,
                                          float *jacobianDet,
                                          cudaTextureObject_t controlPointTexture,
                                          const int3 controlPointImageDims,
                                          const unsigned controlPointNumber,
                                          const mat33 reorientation) {
    __shared__ float xbasis[9];
    __shared__ float ybasis[9];

    if (threadIdx.x < 9)
        GetFirstDerivativeBasisValues2D(threadIdx.x, xbasis, ybasis);
    __syncthreads();

    const unsigned tid = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < controlPointNumber) {
        const auto [x, y, z] = IndexToDims<false>(tid, controlPointImageDims);

        if (0 < x && x < controlPointImageDims.x - 1 && 0 < y && y < controlPointImageDims.y - 1) {
            float2 tx{}, ty{};
            unsigned index = 0;
            for (int b = y - 1; b < y + 2; ++b) {
                for (int a = x - 1; a < x + 2; ++a) {
                    const int indexXY = b * controlPointImageDims.x + a;
                    const float4 controlPointValues = tex1Dfetch<float4>(controlPointTexture, indexXY);
                    tx.x += xbasis[index] * controlPointValues.x;
                    tx.y += ybasis[index] * controlPointValues.x;
                    ty.x += xbasis[index] * controlPointValues.y;
                    ty.y += ybasis[index] * controlPointValues.y;
                    index++;
                }
            }

            // The jacobian matrix is reoriented
            float2 tx2, ty2;
            tx2.x = reorientation.m[0][0] * tx.x + reorientation.m[0][1] * ty.x;
            tx2.y = reorientation.m[0][0] * tx.y + reorientation.m[0][1] * ty.y;
            ty2.x = reorientation.m[1][0] * tx.x + reorientation.m[1][1] * ty.x;
            ty2.y = reorientation.m[1][0] * tx.y + reorientation.m[1][1] * ty.y;

            // The Jacobian matrix is stored
            index = tid * 4;
            jacobianMatrices[index++] = tx2.x;
            jacobianMatrices[index++] = tx2.y;
            jacobianMatrices[index++] = ty2.x;
            jacobianMatrices[index] = ty2.y;

            // The Jacobian determinant is computed and stored
            jacobianDet[tid] = tx2.x * ty2.y - tx2.y * ty2.x;
        } else {
            unsigned index = tid * 4;
            jacobianMatrices[index++] = 1.f;
            jacobianMatrices[index++] = 0.f;
            jacobianMatrices[index++] = 0.f;
            jacobianMatrices[index] = 1.f;
            jacobianDet[tid] = 1.f;
        }
    }
}
/* *************************************************************** */
__global__ void GetApproxJacobianValues3d(float *jacobianMatrices,
                                          float *jacobianDet,
                                          cudaTextureObject_t controlPointTexture,
                                          const int3 controlPointImageDims,
                                          const unsigned controlPointNumber,
                                          const mat33 reorientation) {
    __shared__ float xbasis[27];
    __shared__ float ybasis[27];
    __shared__ float zbasis[27];

    if (threadIdx.x < 27)
        GetFirstDerivativeBasisValues3D(threadIdx.x, xbasis, ybasis, zbasis);
    __syncthreads();

    const unsigned tid = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < controlPointNumber) {
        const auto [x, y, z] = IndexToDims<true>(tid, controlPointImageDims);

        if (0 < x && x < controlPointImageDims.x - 1 && 0 < y && y < controlPointImageDims.y - 1 && 0 < z && z < controlPointImageDims.z - 1) {
            float3 tx{}, ty{}, tz{};
            unsigned index = 0;
            for (int c = z - 1; c < z + 2; ++c) {
                for (int b = y - 1; b < y + 2; ++b) {
                    for (int a = x - 1; a < x + 2; ++a) {
                        const int indexXYZ = (c * controlPointImageDims.y + b) * controlPointImageDims.x + a;
                        const float4 controlPointValues = tex1Dfetch<float4>(controlPointTexture, indexXYZ);
                        tx.x += xbasis[index] * controlPointValues.x;
                        tx.y += ybasis[index] * controlPointValues.x;
                        tx.z += zbasis[index] * controlPointValues.x;
                        ty.x += xbasis[index] * controlPointValues.y;
                        ty.y += ybasis[index] * controlPointValues.y;
                        ty.z += zbasis[index] * controlPointValues.y;
                        tz.x += xbasis[index] * controlPointValues.z;
                        tz.y += ybasis[index] * controlPointValues.z;
                        tz.z += zbasis[index] * controlPointValues.z;
                        index++;
                    }
                }
            }

            // The jacobian matrix is reoriented
            float3 tx2, ty2, tz2;
            tx2.x = reorientation.m[0][0] * tx.x + reorientation.m[0][1] * ty.x + reorientation.m[0][2] * tz.x;
            tx2.y = reorientation.m[0][0] * tx.y + reorientation.m[0][1] * ty.y + reorientation.m[0][2] * tz.y;
            tx2.z = reorientation.m[0][0] * tx.z + reorientation.m[0][1] * ty.z + reorientation.m[0][2] * tz.z;
            ty2.x = reorientation.m[1][0] * tx.x + reorientation.m[1][1] * ty.x + reorientation.m[1][2] * tz.x;
            ty2.y = reorientation.m[1][0] * tx.y + reorientation.m[1][1] * ty.y + reorientation.m[1][2] * tz.y;
            ty2.z = reorientation.m[1][0] * tx.z + reorientation.m[1][1] * ty.z + reorientation.m[1][2] * tz.z;
            tz2.x = reorientation.m[2][0] * tx.x + reorientation.m[2][1] * ty.x + reorientation.m[2][2] * tz.x;
            tz2.y = reorientation.m[2][0] * tx.y + reorientation.m[2][1] * ty.y + reorientation.m[2][2] * tz.y;
            tz2.z = reorientation.m[2][0] * tx.z + reorientation.m[2][1] * ty.z + reorientation.m[2][2] * tz.z;

            // The Jacobian matrix is stored
            index = tid * 9;
            jacobianMatrices[index++] = tx2.x;
            jacobianMatrices[index++] = tx2.y;
            jacobianMatrices[index++] = tx2.z;
            jacobianMatrices[index++] = ty2.x;
            jacobianMatrices[index++] = ty2.y;
            jacobianMatrices[index++] = ty2.z;
            jacobianMatrices[index++] = tz2.x;
            jacobianMatrices[index++] = tz2.y;
            jacobianMatrices[index] = tz2.z;

            // The Jacobian determinant is computed and stored
            jacobianDet[tid] = tx2.x * ty2.y * tz2.z
                + tx2.y * ty2.z * tz2.x
                + tx2.z * ty2.x * tz2.y
                - tx2.x * ty2.z * tz2.y
                - tx2.y * ty2.x * tz2.z
                - tx2.z * ty2.y * tz2.x;
        } else {
            unsigned index = tid * 9;
            jacobianMatrices[index++] = 1.f;
            jacobianMatrices[index++] = 0.f;
            jacobianMatrices[index++] = 0.f;
            jacobianMatrices[index++] = 0.f;
            jacobianMatrices[index++] = 1.f;
            jacobianMatrices[index++] = 0.f;
            jacobianMatrices[index++] = 0.f;
            jacobianMatrices[index++] = 0.f;
            jacobianMatrices[index] = 1.f;
            jacobianDet[tid] = 1.f;
        }
    }
}
/* *************************************************************** */
// See GetJacobianValues3d for aligned and voxelToGrid
template<bool aligned>
__global__ void GetJacobianValues2d(float *jacobianMatrices,
                                    float *jacobianDet,
                                    cudaTextureObject_t controlPointTexture,
                                    const int3 controlPointImageDims,
                                    const float3 controlPointSpacing,
                                    const int3 referenceImageDims,
                                    const unsigned voxelNumber,
                                    const mat33 reorientation,
                                    const mat44 voxelToGrid) {
    const unsigned tid = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < voxelNumber) {
        const auto [x, y, z] = IndexToDims<false>(tid, referenceImageDims);

        // the "nearest previous" node is determined [0,0,0], with the position relative to it
        int2 nodePre;
        float2 relativePosition;
        if constexpr (aligned) {
            nodePre = make_int2(Floor<int>((float)x / controlPointSpacing.x), Floor<int>((float)y / controlPointSpacing.y));
            relativePosition = make_float2(fabsf((float)x / controlPointSpacing.x - (float)nodePre.x),
                                           fabsf((float)y / controlPointSpacing.y - (float)nodePre.y));
        } else {
            const float voxel[3] = { (float)x, (float)y, 0.f };
            float grid[3];
            Mat44Mul(voxelToGrid, voxel, grid);
            const int2 gridFloor = make_int2(Floor<int>(grid[0]), Floor<int>(grid[1]));
            nodePre = make_int2(gridFloor.x - 1, gridFloor.y - 1);
            relativePosition = make_float2(grid[0] - gridFloor.x, grid[1] - gridFloor.y);
        }

        float xBasis[4], yBasis[4], xFirst[4], yFirst[4];
        GetFirstBSplineValues(relativePosition.x, xBasis, xFirst);
        GetFirstBSplineValues(relativePosition.y, yBasis, yFirst);

        float2 tx{}, ty{};
        for (int b = 0; b < 4; ++b) {
            int indexXY = (nodePre.y + b) * controlPointImageDims.x + nodePre.x;

            float4 nodeCoefficient = tex1Dfetch<float4>(controlPointTexture, indexXY++);
            float2 basis = make_float2(xFirst[0] * yBasis[b], xBasis[0] * yFirst[b]);
            tx = tx + nodeCoefficient.x * basis;
            ty = ty + nodeCoefficient.y * basis;

            nodeCoefficient = tex1Dfetch<float4>(controlPointTexture, indexXY++);
            basis = make_float2(xFirst[1] * yBasis[b], xBasis[1] * yFirst[b]);
            tx = tx + nodeCoefficient.x * basis;
            ty = ty + nodeCoefficient.y * basis;

            nodeCoefficient = tex1Dfetch<float4>(controlPointTexture, indexXY++);
            basis = make_float2(xFirst[2] * yBasis[b], xBasis[2] * yFirst[b]);
            tx = tx + nodeCoefficient.x * basis;
            ty = ty + nodeCoefficient.y * basis;

            nodeCoefficient = tex1Dfetch<float4>(controlPointTexture, indexXY);
            basis = make_float2(xFirst[3] * yBasis[b], xBasis[3] * yFirst[b]);
            tx = tx + nodeCoefficient.x * basis;
            ty = ty + nodeCoefficient.y * basis;
        }

        // The jacobian matrix is reoriented
        float2 tx2, ty2;
        tx2.x = reorientation.m[0][0] * tx.x + reorientation.m[0][1] * ty.x;
        tx2.y = reorientation.m[0][0] * tx.y + reorientation.m[0][1] * ty.y;
        ty2.x = reorientation.m[1][0] * tx.x + reorientation.m[1][1] * ty.x;
        ty2.y = reorientation.m[1][0] * tx.y + reorientation.m[1][1] * ty.y;

        // The Jacobian matrix is stored
        unsigned index = tid * 4;
        jacobianMatrices[index++] = tx2.x;
        jacobianMatrices[index++] = tx2.y;
        jacobianMatrices[index++] = ty2.x;
        jacobianMatrices[index] = ty2.y;

        // The Jacobian determinant is computed and stored
        jacobianDet[tid] = tx2.x * ty2.y - tx2.y * ty2.x;
    }
}
/* *************************************************************** */
// aligned: the grid and the reference image are aligned, and a voxel is located in the grid from its index
// and the grid spacing in voxels. Otherwise, e.g. for a grid with an affine extension, it is located through
// voxelToGrid, with the same single-precision positions as on the CPU (reg_cubic_spline_jacobian3D)
template<bool aligned>
__global__ void GetJacobianValues3d(float *jacobianMatrices,
                                    float *jacobianDet,
                                    cudaTextureObject_t controlPointTexture,
                                    const int3 controlPointImageDims,
                                    const float3 controlPointSpacing,
                                    const int3 referenceImageDims,
                                    const unsigned voxelNumber,
                                    const mat33 reorientation,
                                    const mat44 voxelToGrid) {
    const unsigned tid = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < voxelNumber) {
        const auto [x, y, z] = IndexToDims<true>(tid, referenceImageDims);

        // the "nearest previous" node is determined [0,0,0], with the position relative to it
        int3 nodePre;
        float3 relativePosition;
        if constexpr (aligned) {
            nodePre = make_int3(Floor<int>((float)x / controlPointSpacing.x),
                                Floor<int>((float)y / controlPointSpacing.y),
                                Floor<int>((float)z / controlPointSpacing.z));
            relativePosition = make_float3(fabsf((float)x / controlPointSpacing.x - (float)nodePre.x),
                                           fabsf((float)y / controlPointSpacing.y - (float)nodePre.y),
                                           fabsf((float)z / controlPointSpacing.z - (float)nodePre.z));
        } else {
            const float voxel[3] = { (float)x, (float)y, (float)z };
            float grid[3];
            Mat44Mul(voxelToGrid, voxel, grid);
            const int3 gridFloor = make_int3(Floor<int>(grid[0]), Floor<int>(grid[1]), Floor<int>(grid[2]));
            nodePre = make_int3(gridFloor.x - 1, gridFloor.y - 1, gridFloor.z - 1);
            relativePosition = make_float3(grid[0] - gridFloor.x, grid[1] - gridFloor.y, grid[2] - gridFloor.z);
        }

        extern __shared__ float yFirst[];
        float *zFirst = &yFirst[4 * blockDim.x * blockDim.y * blockDim.z];

        float xBasis[4], yBasis[4], zBasis[4], xFirst[4];
        const unsigned sharedMemIndex = 4 * threadIdx.x;
        GetFirstBSplineValues(relativePosition.x, xBasis, xFirst);
        GetFirstBSplineValues(relativePosition.y, yBasis, &yFirst[sharedMemIndex]);
        GetFirstBSplineValues(relativePosition.z, zBasis, &zFirst[sharedMemIndex]);

        float3 tx{}, ty{}, tz{};
        for (int c = 0; c < 4; ++c) {
            for (int b = 0; b < 4; ++b) {
                int indexXYZ = ((nodePre.z + c) * controlPointImageDims.y + nodePre.y + b) * controlPointImageDims.x + nodePre.x;
                float3 basisXY{ yBasis[b] * zBasis[c], yFirst[sharedMemIndex + b] * zBasis[c], yBasis[b] * zFirst[sharedMemIndex + c] };

                float4 nodeCoefficient = tex1Dfetch<float4>(controlPointTexture, indexXYZ++);
                float3 basis = make_float3(xFirst[0], xBasis[0], xBasis[0]) * basisXY;
                tx = tx + nodeCoefficient.x * basis;
                ty = ty + nodeCoefficient.y * basis;
                tz = tz + nodeCoefficient.z * basis;

                nodeCoefficient = tex1Dfetch<float4>(controlPointTexture, indexXYZ++);
                basis = make_float3(xFirst[1], xBasis[1], xBasis[1]) * basisXY;
                tx = tx + nodeCoefficient.x * basis;
                ty = ty + nodeCoefficient.y * basis;
                tz = tz + nodeCoefficient.z * basis;

                nodeCoefficient = tex1Dfetch<float4>(controlPointTexture, indexXYZ++);
                basis = make_float3(xFirst[2], xBasis[2], xBasis[2]) * basisXY;
                tx = tx + nodeCoefficient.x * basis;
                ty = ty + nodeCoefficient.y * basis;
                tz = tz + nodeCoefficient.z * basis;

                nodeCoefficient = tex1Dfetch<float4>(controlPointTexture, indexXYZ);
                basis = make_float3(xFirst[3], xBasis[3], xBasis[3]) * basisXY;
                tx = tx + nodeCoefficient.x * basis;
                ty = ty + nodeCoefficient.y * basis;
                tz = tz + nodeCoefficient.z * basis;
            }
        }

        // The jacobian matrix is reoriented
        float3 tx2, ty2, tz2;
        tx2.x = reorientation.m[0][0] * tx.x + reorientation.m[0][1] * ty.x + reorientation.m[0][2] * tz.x;
        tx2.y = reorientation.m[0][0] * tx.y + reorientation.m[0][1] * ty.y + reorientation.m[0][2] * tz.y;
        tx2.z = reorientation.m[0][0] * tx.z + reorientation.m[0][1] * ty.z + reorientation.m[0][2] * tz.z;
        ty2.x = reorientation.m[1][0] * tx.x + reorientation.m[1][1] * ty.x + reorientation.m[1][2] * tz.x;
        ty2.y = reorientation.m[1][0] * tx.y + reorientation.m[1][1] * ty.y + reorientation.m[1][2] * tz.y;
        ty2.z = reorientation.m[1][0] * tx.z + reorientation.m[1][1] * ty.z + reorientation.m[1][2] * tz.z;
        tz2.x = reorientation.m[2][0] * tx.x + reorientation.m[2][1] * ty.x + reorientation.m[2][2] * tz.x;
        tz2.y = reorientation.m[2][0] * tx.y + reorientation.m[2][1] * ty.y + reorientation.m[2][2] * tz.y;
        tz2.z = reorientation.m[2][0] * tx.z + reorientation.m[2][1] * ty.z + reorientation.m[2][2] * tz.z;

        // The Jacobian matrix is stored
        unsigned index = tid * 9;
        jacobianMatrices[index++] = tx2.x;
        jacobianMatrices[index++] = tx2.y;
        jacobianMatrices[index++] = tx2.z;
        jacobianMatrices[index++] = ty2.x;
        jacobianMatrices[index++] = ty2.y;
        jacobianMatrices[index++] = ty2.z;
        jacobianMatrices[index++] = tz2.x;
        jacobianMatrices[index++] = tz2.y;
        jacobianMatrices[index] = tz2.z;

        // The Jacobian determinant is computed and stored
        jacobianDet[tid] = tx2.x * ty2.y * tz2.z
            + tx2.y * ty2.z * tz2.x
            + tx2.z * ty2.x * tz2.y
            - tx2.x * ty2.z * tz2.y
            - tx2.y * ty2.x * tz2.z
            - tx2.z * ty2.y * tz2.x;
    }
}
/* *************************************************************** */
__global__ void LogSquaredValues(float *det, const unsigned voxelNumber) {
    const unsigned tid = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < voxelNumber) {
        const float val = logf(det[tid]);
        det[tid] = val * val;
    }
}
/* *************************************************************** */
__device__ void GetJacobianGradientValues2d(float *jacobianMatrix,
                                            float detJac,
                                            float basisX,
                                            float basisY,
                                            float2 *jacobianConstraint) {
    jacobianConstraint->x += detJac * (basisX * jacobianMatrix[3] - basisY * jacobianMatrix[2]);
    jacobianConstraint->y += detJac * (basisY * jacobianMatrix[0] - basisX * jacobianMatrix[1]);
}
/* *************************************************************** */
__device__ void GetJacobianGradientValues3d(float *jacobianMatrix,
                                            float detJac,
                                            float basisX,
                                            float basisY,
                                            float basisZ,
                                            float3 *jacobianConstraint) {
    jacobianConstraint->x += detJac * (
        basisX * (jacobianMatrix[4] * jacobianMatrix[8] - jacobianMatrix[5] * jacobianMatrix[7]) +
        basisY * (jacobianMatrix[5] * jacobianMatrix[6] - jacobianMatrix[3] * jacobianMatrix[8]) +
        basisZ * (jacobianMatrix[3] * jacobianMatrix[7] - jacobianMatrix[4] * jacobianMatrix[6]));

    jacobianConstraint->y += detJac * (
        basisX * (jacobianMatrix[2] * jacobianMatrix[7] - jacobianMatrix[1] * jacobianMatrix[8]) +
        basisY * (jacobianMatrix[0] * jacobianMatrix[8] - jacobianMatrix[2] * jacobianMatrix[6]) +
        basisZ * (jacobianMatrix[1] * jacobianMatrix[6] - jacobianMatrix[0] * jacobianMatrix[7]));

    jacobianConstraint->z += detJac * (
        basisX * (jacobianMatrix[1] * jacobianMatrix[5] - jacobianMatrix[2] * jacobianMatrix[4]) +
        basisY * (jacobianMatrix[2] * jacobianMatrix[3] - jacobianMatrix[0] * jacobianMatrix[5]) +
        basisZ * (jacobianMatrix[0] * jacobianMatrix[4] - jacobianMatrix[1] * jacobianMatrix[3]));
}
/* *************************************************************** */
__global__ void ComputeApproxJacGradient2d(float4 *gradient,
                                           cudaTextureObject_t jacobianDeterminantTexture,
                                           cudaTextureObject_t jacobianMatricesTexture,
                                           const int3 controlPointImageDims,
                                           const unsigned controlPointNumber,
                                           const mat33 reorientation,
                                           const float3 weight) {
    __shared__ float xbasis[9];
    __shared__ float ybasis[9];

    if (threadIdx.x < 9)
        GetFirstDerivativeBasisValues2D(threadIdx.x, xbasis, ybasis);
    __syncthreads();

    const unsigned tid = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < controlPointNumber) {
        const auto [x, y, z] = IndexToDims<false>(tid, controlPointImageDims);

        float2 jacobianGradient{};
        unsigned index = 8;
        for (int pixelY = y - 1; pixelY < y + 2; ++pixelY) {
            if (0 < pixelY && pixelY < controlPointImageDims.y - 1) {
                int jacIndex = pixelY * controlPointImageDims.x + x - 1;
                for (int pixelX = (int)(x - 1); pixelX < (int)(x + 2); ++pixelX) {
                    if (0 < pixelX && pixelX < controlPointImageDims.x - 1) {
                        float detJac = tex1Dfetch<float>(jacobianDeterminantTexture, jacIndex);
                        if (detJac > 0.f) {
                            detJac = 2.f * logf(detJac) / detJac;
                            float jacobianMatrix[4];
                            jacobianMatrix[0] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex * 4);
                            jacobianMatrix[1] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex * 4 + 1);
                            jacobianMatrix[2] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex * 4 + 2);
                            jacobianMatrix[3] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex * 4 + 3);
                            GetJacobianGradientValues2d(jacobianMatrix, detJac, xbasis[index], ybasis[index], &jacobianGradient);
                        }
                    }
                    jacIndex++;
                    index--;
                }
            } else index -= 3;
        }

        gradient[tid] = gradient[tid] + make_float4(
            weight.x * (reorientation.m[0][0] * jacobianGradient.x + reorientation.m[0][1] * jacobianGradient.y),
            weight.y * (reorientation.m[1][0] * jacobianGradient.x + reorientation.m[1][1] * jacobianGradient.y),
            0.f, 0.f);
    }
}
/* *************************************************************** */
__global__ void ComputeApproxJacGradient3d(float4 *gradient,
                                           cudaTextureObject_t jacobianDeterminantTexture,
                                           cudaTextureObject_t jacobianMatricesTexture,
                                           const int3 controlPointImageDims,
                                           const unsigned controlPointNumber,
                                           const mat33 reorientation,
                                           const float3 weight) {
    __shared__ float xbasis[27];
    __shared__ float ybasis[27];
    __shared__ float zbasis[27];

    if (threadIdx.x < 27)
        GetFirstDerivativeBasisValues3D(threadIdx.x, xbasis, ybasis, zbasis);
    __syncthreads();

    const unsigned tid = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < controlPointNumber) {
        const auto [x, y, z] = IndexToDims<true>(tid, controlPointImageDims);

        float3 jacobianGradient{};
        unsigned index = 26;
        for (int pixelZ = z - 1; pixelZ < z + 2; ++pixelZ) {
            if (0 < pixelZ && pixelZ < controlPointImageDims.z - 1) {
                for (int pixelY = y - 1; pixelY < y + 2; ++pixelY) {
                    if (0 < pixelY && pixelY < controlPointImageDims.y - 1) {
                        int jacIndex = (pixelZ * controlPointImageDims.y + pixelY) * controlPointImageDims.x + x - 1;
                        for (int pixelX = x - 1; pixelX < x + 2; ++pixelX) {
                            if (0 < pixelX && pixelX < controlPointImageDims.x - 1) {
                                float detJac = tex1Dfetch<float>(jacobianDeterminantTexture, jacIndex);
                                if (detJac > 0.f) {
                                    detJac = 2.f * logf(detJac) / detJac;
                                    float jacobianMatrix[9];
                                    jacobianMatrix[0] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex * 9);
                                    jacobianMatrix[1] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex * 9 + 1);
                                    jacobianMatrix[2] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex * 9 + 2);
                                    jacobianMatrix[3] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex * 9 + 3);
                                    jacobianMatrix[4] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex * 9 + 4);
                                    jacobianMatrix[5] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex * 9 + 5);
                                    jacobianMatrix[6] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex * 9 + 6);
                                    jacobianMatrix[7] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex * 9 + 7);
                                    jacobianMatrix[8] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex * 9 + 8);
                                    GetJacobianGradientValues3d(jacobianMatrix, detJac, xbasis[index], ybasis[index], zbasis[index], &jacobianGradient);
                                }
                            }
                            jacIndex++;
                            index--;
                        }
                    } else index -= 3;
                }
            } else index -= 9;
        }

        gradient[tid] = gradient[tid] + make_float4(
            weight.x * (reorientation.m[0][0] * jacobianGradient.x + reorientation.m[0][1] * jacobianGradient.y + reorientation.m[0][2] * jacobianGradient.z),
            weight.y * (reorientation.m[1][0] * jacobianGradient.x + reorientation.m[1][1] * jacobianGradient.y + reorientation.m[1][2] * jacobianGradient.z),
            weight.z * (reorientation.m[2][0] * jacobianGradient.x + reorientation.m[2][1] * jacobianGradient.y + reorientation.m[2][2] * jacobianGradient.z),
            0.f);
    }
}
/* *************************************************************** */
__global__ void ComputeJacGradient2d(float4 *gradient,
                                     cudaTextureObject_t jacobianDeterminantTexture,
                                     cudaTextureObject_t jacobianMatricesTexture,
                                     const int3 controlPointImageDims,
                                     const float3 controlPointVoxelSpacing,
                                     const unsigned controlPointNumber,
                                     const int3 referenceImageDims,
                                     const mat33 reorientation,
                                     const float3 weight) {
    const unsigned tid = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < controlPointNumber) {
        const auto [x, y, z] = IndexToDims<false>(tid, controlPointImageDims);

        float2 jacobianGradient{};
        for (int pixelY = Ceil<int>((y - 3) * controlPointVoxelSpacing.y); pixelY <= Ceil<int>((y + 1) * controlPointVoxelSpacing.y); ++pixelY) {
            if (-1 < pixelY && pixelY < referenceImageDims.y) {
                const int yPre = (int)((float)pixelY / controlPointVoxelSpacing.y);
                float basis = (float)pixelY / controlPointVoxelSpacing.y - (float)yPre;
                float yBasis, yFirst;
                GetBSplineBasisValue(basis, y - yPre, &yBasis, &yFirst);

                for (int pixelX = Ceil<int>((x - 3) * controlPointVoxelSpacing.x); pixelX <= Ceil<int>((x + 1) * controlPointVoxelSpacing.x); ++pixelX) {
                    if (-1 < pixelX && pixelX < referenceImageDims.x && (yFirst != 0.f || yBasis != 0.f)) {
                        const int xPre = (int)((float)pixelX / controlPointVoxelSpacing.x);
                        basis = (float)pixelX / controlPointVoxelSpacing.x - (float)xPre;
                        float xBasis, xFirst;
                        GetBSplineBasisValue(basis, x - xPre, &xBasis, &xFirst);

                        int jacIndex = pixelY * referenceImageDims.x + pixelX;
                        float detJac = tex1Dfetch<float>(jacobianDeterminantTexture, jacIndex);

                        if (detJac > 0.f && (xFirst != 0.f || xBasis != 0.f)) {
                            detJac = 2.f * logf(detJac) / detJac;
                            float jacobianMatrix[4];
                            jacIndex *= 4;
                            jacobianMatrix[0] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                            jacobianMatrix[1] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                            jacobianMatrix[2] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                            jacobianMatrix[3] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex);
                            const float2 basisValues = { xFirst * yBasis, xBasis * yFirst };
                            GetJacobianGradientValues2d(jacobianMatrix, detJac, basisValues.x, basisValues.y, &jacobianGradient);
                        }
                    }
                }
            }
        }
        gradient[tid] = gradient[tid] + make_float4(
            weight.x * (reorientation.m[0][0] * jacobianGradient.x + reorientation.m[0][1] * jacobianGradient.y),
            weight.y * (reorientation.m[1][0] * jacobianGradient.x + reorientation.m[1][1] * jacobianGradient.y),
            0.f, 0.f);
    }
}
/* *************************************************************** */
__global__ void ComputeJacGradient3d(float4 *gradient,
                                     cudaTextureObject_t jacobianDeterminantTexture,
                                     cudaTextureObject_t jacobianMatricesTexture,
                                     const int3 controlPointImageDims,
                                     const float3 controlPointVoxelSpacing,
                                     const unsigned controlPointNumber,
                                     const int3 referenceImageDims,
                                     const mat33 reorientation,
                                     const float3 weight) {
    const unsigned tid = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < controlPointNumber) {
        const auto [x, y, z] = IndexToDims<true>(tid, controlPointImageDims);

        float3 jacobianGradient{};
        for (int pixelZ = Ceil<int>((z - 3) * controlPointVoxelSpacing.z); pixelZ <= Ceil<int>((z + 1) * controlPointVoxelSpacing.z); ++pixelZ) {
            if (-1 < pixelZ && pixelZ < referenceImageDims.z) {
                const int zPre = (int)((float)pixelZ / controlPointVoxelSpacing.z);
                float basis = (float)pixelZ / controlPointVoxelSpacing.z - (float)zPre;
                float zBasis, zFirst;
                GetBSplineBasisValue(basis, z - zPre, &zBasis, &zFirst);

                for (int pixelY = Ceil<int>((y - 3) * controlPointVoxelSpacing.y); pixelY <= Ceil<int>((y + 1) * controlPointVoxelSpacing.y); ++pixelY) {
                    if (-1 < pixelY && pixelY < referenceImageDims.y && (zFirst != 0.f || zBasis != 0.f)) {
                        const int yPre = (int)((float)pixelY / controlPointVoxelSpacing.y);
                        basis = (float)pixelY / controlPointVoxelSpacing.y - (float)yPre;
                        float yBasis, yFirst;
                        GetBSplineBasisValue(basis, y - yPre, &yBasis, &yFirst);

                        for (int pixelX = Ceil<int>((x - 3) * controlPointVoxelSpacing.x); pixelX <= Ceil<int>((x + 1) * controlPointVoxelSpacing.x); ++pixelX) {
                            if (-1 < pixelX && pixelX < referenceImageDims.x && (yFirst != 0.f || yBasis != 0.f)) {
                                const int xPre = (int)((float)pixelX / controlPointVoxelSpacing.x);
                                basis = (float)pixelX / controlPointVoxelSpacing.x - (float)xPre;
                                float xBasis, xFirst;
                                GetBSplineBasisValue(basis, x - xPre, &xBasis, &xFirst);

                                int jacIndex = (pixelZ * referenceImageDims.y + pixelY) * referenceImageDims.x + pixelX;
                                float detJac = tex1Dfetch<float>(jacobianDeterminantTexture, jacIndex);

                                if (detJac > 0.f && (xFirst != 0.f || xBasis != 0.f)) {
                                    detJac = 2.f * logf(detJac) / detJac;
                                    float jacobianMatrix[9];
                                    jacIndex *= 9;
                                    jacobianMatrix[0] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[1] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[2] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[3] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[4] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[5] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[6] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[7] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[8] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex);

                                    const float3 basisValues = {
                                        xFirst * yBasis * zBasis,
                                        xBasis * yFirst * zBasis,
                                        xBasis * yBasis * zFirst
                                    };
                                    GetJacobianGradientValues3d(jacobianMatrix, detJac, basisValues.x, basisValues.y, basisValues.z, &jacobianGradient);
                                }
                            }
                        }
                    }
                }
            }
        }
        gradient[tid] = gradient[tid] + make_float4(
            weight.x * (reorientation.m[0][0] * jacobianGradient.x + reorientation.m[0][1] * jacobianGradient.y + reorientation.m[0][2] * jacobianGradient.z),
            weight.y * (reorientation.m[1][0] * jacobianGradient.x + reorientation.m[1][1] * jacobianGradient.y + reorientation.m[1][2] * jacobianGradient.z),
            weight.z * (reorientation.m[2][0] * jacobianGradient.x + reorientation.m[2][1] * jacobianGradient.y + reorientation.m[2][2] * jacobianGradient.z),
            0.f);
    }
}
/* *************************************************************** */
// Jacobian matrix stored for a voxel or control point, row by row: 3x3 in 3D, 2x2 in 2D
template<bool is3d>
__device__ __inline__ void FetchJacobianMatrix(cudaTextureObject_t jacobianMatricesTexture, const int index, float *jacobianMatrix) {
    constexpr int size = is3d ? 9 : 4;
    for (int i = 0; i < size; ++i)
        jacobianMatrix[i] = tex1Dfetch<float>(jacobianMatricesTexture, index * size + i);
}
/* *************************************************************** */
// Calls function(voxelIndex, value, first) for every reference voxel within the support of the control point
// node, on a grid that is not aligned with the reference image, as reg_spline_forEachVoxelOfNode does on the
// CPU: a voxel at grid position u depends on the control points floor(u)-1 .. floor(u)+2 along each axis, so
// the bounding box in the reference image of [node-2, node+2) is scanned and each voxel is checked. value[a]
// and first[a] are the control point's basis value and derivative at the voxel along grid axis a (value[2] = 1
// and first[2] = 0 in 2D)
template<bool is3d, typename Function>
__device__ void ForEachVoxelOfNode(const int3 node,
                                   const int3 referenceImageDims,
                                   const mat44& voxelToGrid,
                                   const mat44& gridToVoxel,
                                   Function&& function) {
    constexpr int dim = is3d ? 3 : 2;
    const int nodeIndex[3] = { node.x, node.y, node.z };
    const int imageSize[3] = { referenceImageDims.x, referenceImageDims.y, is3d ? referenceImageDims.z : 1 };
    float low[3] = { 0, 0, 0 }, high[3] = { 0, 0, 0 };
    for (int corner = 0; corner < (is3d ? 8 : 4); ++corner) {
        const float gridCorner[3] = { (float)(node.x + ((corner & 1) ? 2 : -2)),
                                      (float)(node.y + ((corner & 2) ? 2 : -2)),
                                      is3d ? (float)(node.z + ((corner & 4) ? 2 : -2)) : 0.f };
        float voxelCorner[3];
        Mat44Mul(gridToVoxel, gridCorner, voxelCorner);
        for (int a = 0; a < dim; ++a) {
            if (corner == 0 || voxelCorner[a] < low[a]) low[a] = voxelCorner[a];
            if (corner == 0 || voxelCorner[a] > high[a]) high[a] = voxelCorner[a];
        }
    }
    int start[3] = { 0, 0, 0 }, end[3] = { 0, 0, 0 };
    for (int a = 0; a < dim; ++a) {
        start[a] = max(0, Floor<int>(low[a]) - 1);
        end[a] = min(imageSize[a] - 1, Ceil<int>(high[a]) + 1);
    }
    for (int pixelZ = start[2]; pixelZ <= end[2]; ++pixelZ) {
        for (int pixelY = start[1]; pixelY <= end[1]; ++pixelY) {
            for (int pixelX = start[0]; pixelX <= end[0]; ++pixelX) {
                const float voxel[3] = { (float)pixelX, (float)pixelY, (float)pixelZ };
                float grid[3];
                Mat44Mul(voxelToGrid, voxel, grid);
                float value[3] = { 1.f, 1.f, 1.f }, first[3] = { 0.f, 0.f, 0.f };
                bool inSupport = true;
                for (int a = 0; a < dim && inSupport; ++a) {
                    const int pre = Floor<int>(grid[a]);
                    const int index = nodeIndex[a] - (pre - 1);
                    inSupport = index >= 0 && index < 4;
                    if (inSupport) {
                        float values[4], firsts[4];
                        GetFirstBSplineValues(grid[a] - pre, values, firsts);
                        value[a] = values[index];
                        first[a] = firsts[index];
                    }
                }
                if (!inSupport) continue;
                function((pixelZ * imageSize[1] + pixelY) * imageSize[0] + pixelX, value, first);
            }
        }
    }
}
/* *************************************************************** */
// Exact gradient (ComputeJacGradient2d/3d) for a grid that is not aligned with the reference image
template<bool is3d>
__global__ void ComputeJacGradientUnaligned(float4 *gradient,
                                            cudaTextureObject_t jacobianDeterminantTexture,
                                            cudaTextureObject_t jacobianMatricesTexture,
                                            const int3 controlPointImageDims,
                                            const unsigned controlPointNumber,
                                            const int3 referenceImageDims,
                                            const mat44 voxelToGrid,
                                            const mat44 gridToVoxel,
                                            const mat33 reorientation,
                                            const float3 weight) {
    const unsigned tid = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < controlPointNumber) {
        const auto [x, y, z] = IndexToDims<is3d>(tid, controlPointImageDims);
        float3 jacobianGradient{};
        float2 jacobianGradient2d{};
        ForEachVoxelOfNode<is3d>(make_int3(x, y, z), referenceImageDims, voxelToGrid, gridToVoxel,
                                 [&](const int voxelIndex, const float *value, const float *first) {
            const float3 basisValues = make_float3(first[0] * value[1] * value[2], value[0] * first[1] * value[2],
                                                   value[0] * value[1] * first[2]);
            float detJac = tex1Dfetch<float>(jacobianDeterminantTexture, voxelIndex);
            if (detJac > 0.f) {
                detJac = 2.f * logf(detJac) / detJac;
                float jacobianMatrix[is3d ? 9 : 4];
                FetchJacobianMatrix<is3d>(jacobianMatricesTexture, voxelIndex, jacobianMatrix);
                if constexpr (is3d)
                    GetJacobianGradientValues3d(jacobianMatrix, detJac, basisValues.x, basisValues.y, basisValues.z, &jacobianGradient);
                else GetJacobianGradientValues2d(jacobianMatrix, detJac, basisValues.x, basisValues.y, &jacobianGradient2d);
            }
        });
        if constexpr (is3d) {
            gradient[tid] = gradient[tid] + make_float4(
                weight.x * (reorientation.m[0][0] * jacobianGradient.x + reorientation.m[0][1] * jacobianGradient.y + reorientation.m[0][2] * jacobianGradient.z),
                weight.y * (reorientation.m[1][0] * jacobianGradient.x + reorientation.m[1][1] * jacobianGradient.y + reorientation.m[1][2] * jacobianGradient.z),
                weight.z * (reorientation.m[2][0] * jacobianGradient.x + reorientation.m[2][1] * jacobianGradient.y + reorientation.m[2][2] * jacobianGradient.z),
                0.f);
        } else {
            gradient[tid] = gradient[tid] + make_float4(
                weight.x * (reorientation.m[0][0] * jacobianGradient2d.x + reorientation.m[0][1] * jacobianGradient2d.y),
                weight.y * (reorientation.m[1][0] * jacobianGradient2d.x + reorientation.m[1][1] * jacobianGradient2d.y),
                0.f, 0.f);
        }
    }
}
/* *************************************************************** */
// Folding correction of one control point, as on the CPU (reg_spline_correctFolding*). foldingCorrection
// is the gradient of the sum of the negative or zero determinants the node influences, with respect to the
// node position in grid voxels, and reorientation maps it to mm. A non-zero component on any axis means
// the node influences such a determinant; the node then moves by 0.2 mm along the mapped gradient
__device__ static void ApplyFoldingCorrection2d(float4& controlPoint, const float2 foldingCorrection, const mat33& reorientation) {
    if (foldingCorrection.x == 0.f && foldingCorrection.y == 0.f) return;
    const float2 gradient = {
        reorientation.m[0][0] * foldingCorrection.x + reorientation.m[0][1] * foldingCorrection.y,
        reorientation.m[1][0] * foldingCorrection.x + reorientation.m[1][1] * foldingCorrection.y
    };
    const float norm = 5.f * sqrtf(gradient.x * gradient.x + gradient.y * gradient.y);
    if (norm > 0.f)
        controlPoint = controlPoint + make_float4(gradient.x / norm, gradient.y / norm, 0.f, 0.f);
}
/* *************************************************************** */
__device__ static void ApplyFoldingCorrection3d(float4& controlPoint, const float3 foldingCorrection, const mat33& reorientation) {
    if (foldingCorrection.x == 0.f && foldingCorrection.y == 0.f && foldingCorrection.z == 0.f) return;
    const float3 gradient = {
        reorientation.m[0][0] * foldingCorrection.x + reorientation.m[0][1] * foldingCorrection.y + reorientation.m[0][2] * foldingCorrection.z,
        reorientation.m[1][0] * foldingCorrection.x + reorientation.m[1][1] * foldingCorrection.y + reorientation.m[1][2] * foldingCorrection.z,
        reorientation.m[2][0] * foldingCorrection.x + reorientation.m[2][1] * foldingCorrection.y + reorientation.m[2][2] * foldingCorrection.z
    };
    const float norm = 5.f * sqrtf(gradient.x * gradient.x + gradient.y * gradient.y + gradient.z * gradient.z);
    if (norm > 0.f)
        controlPoint = controlPoint + make_float4(gradient.x / norm, gradient.y / norm, gradient.z / norm, 0.f);
}
/* *************************************************************** */
__global__ void ApproxCorrectFolding2d(float4 *controlPointGrid,
                                       cudaTextureObject_t jacobianDeterminantTexture,
                                       cudaTextureObject_t jacobianMatricesTexture,
                                       const int3 controlPointImageDims,
                                       const unsigned controlPointNumber,
                                       const mat33 reorientation) {
    const unsigned tid = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < controlPointNumber) {
        const auto [x, y, z] = IndexToDims<false>(tid, controlPointImageDims);

        float2 foldingCorrection{};
        for (int pixelY = y - 1; pixelY < y + 2; ++pixelY) {
            if (0 < pixelY && pixelY < controlPointImageDims.y - 1) {
                for (int pixelX = x - 1; pixelX < x + 2; ++pixelX) {
                    if (0 < pixelX && pixelX < controlPointImageDims.x - 1) {
                        int jacIndex = pixelY * controlPointImageDims.x + pixelX;
                        const float detJac = tex1Dfetch<float>(jacobianDeterminantTexture, jacIndex);
                        if (detJac <= 0.f) {
                            float jacobianMatrix[4];
                            jacIndex *= 4;
                            jacobianMatrix[0] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                            jacobianMatrix[1] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                            jacobianMatrix[2] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                            jacobianMatrix[3] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex);

                            float xBasis, xFirst, yBasis, yFirst;
                            GetBSplineBasisValue(0.f, x - pixelX + 1, &xBasis, &xFirst);
                            GetBSplineBasisValue(0.f, y - pixelY + 1, &yBasis, &yFirst);
                            GetJacobianGradientValues2d(jacobianMatrix, 1.f, xFirst * yBasis, xBasis * yFirst, &foldingCorrection);
                        }
                    }
                }
            }
        }
        ApplyFoldingCorrection2d(controlPointGrid[tid], foldingCorrection, reorientation);
    }
}
/* *************************************************************** */
__global__ void ApproxCorrectFolding3d(float4 *controlPointGrid,
                                       cudaTextureObject_t jacobianDeterminantTexture,
                                       cudaTextureObject_t jacobianMatricesTexture,
                                       const int3 controlPointImageDims,
                                       const unsigned controlPointNumber,
                                       const mat33 reorientation) {
    const unsigned tid = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < controlPointNumber) {
        const auto [x, y, z] = IndexToDims<true>(tid, controlPointImageDims);

        float3 foldingCorrection{};
        for (int pixelZ = z - 1; pixelZ < z + 2; ++pixelZ) {
            if (0 < pixelZ && pixelZ < controlPointImageDims.z - 1) {
                for (int pixelY = y - 1; pixelY < y + 2; ++pixelY) {
                    if (0 < pixelY && pixelY < controlPointImageDims.y - 1) {
                        for (int pixelX = x - 1; pixelX < x + 2; ++pixelX) {
                            if (0 < pixelX && pixelX < controlPointImageDims.x - 1) {
                                int jacIndex = (pixelZ * controlPointImageDims.y + pixelY) * controlPointImageDims.x + pixelX;
                                float detJac = tex1Dfetch<float>(jacobianDeterminantTexture, jacIndex);
                                if (detJac <= 0.f) {
                                    float jacobianMatrix[9];
                                    jacIndex *= 9;
                                    jacobianMatrix[0] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[1] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[2] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[3] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[4] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[5] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[6] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[7] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[8] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex);

                                    float xBasis, xFirst, yBasis, yFirst, zBasis, zFirst;
                                    GetBSplineBasisValue(0.f, x - pixelX + 1, &xBasis, &xFirst);
                                    GetBSplineBasisValue(0.f, y - pixelY + 1, &yBasis, &yFirst);
                                    GetBSplineBasisValue(0.f, z - pixelZ + 1, &zBasis, &zFirst);

                                    const float3 basisValue = {
                                        xFirst * yBasis * zBasis,
                                        xBasis * yFirst * zBasis,
                                        xBasis * yBasis * zFirst
                                    };
                                    GetJacobianGradientValues3d(jacobianMatrix, 1.f, basisValue.x, basisValue.y, basisValue.z, &foldingCorrection);
                                }
                            }
                        }
                    }
                }
            }
        }
        ApplyFoldingCorrection3d(controlPointGrid[tid], foldingCorrection, reorientation);
    }
}
/* *************************************************************** */
__global__ void CorrectFolding2d(float4 *controlPointGrid,
                                 cudaTextureObject_t jacobianDeterminantTexture,
                                 cudaTextureObject_t jacobianMatricesTexture,
                                 const int3 controlPointImageDims,
                                 const float3 controlPointVoxelSpacing,
                                 const unsigned controlPointNumber,
                                 const int3 referenceImageDims,
                                 const mat33 reorientation) {
    const unsigned tid = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < controlPointNumber) {
        const auto [x, y, z] = IndexToDims<false>(tid, controlPointImageDims);

        float2 foldingCorrection{};
        for (int pixelY = Ceil<int>((y - 3) * controlPointVoxelSpacing.y); pixelY < Ceil<int>((y + 1) * controlPointVoxelSpacing.y); ++pixelY) {
            if (-1 < pixelY && pixelY < referenceImageDims.y) {
                for (int pixelX = Ceil<int>((x - 3) * controlPointVoxelSpacing.x); pixelX < Ceil<int>((x + 1) * controlPointVoxelSpacing.x); ++pixelX) {
                    if (-1 < pixelX && pixelX < referenceImageDims.x) {
                        int jacIndex = pixelY * referenceImageDims.x + pixelX;
                        const float detJac = tex1Dfetch<float>(jacobianDeterminantTexture, jacIndex);
                        if (detJac <= 0.f) {
                            float jacobianMatrix[4];
                            jacIndex *= 4;
                            jacobianMatrix[0] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                            jacobianMatrix[1] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                            jacobianMatrix[2] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                            jacobianMatrix[3] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex);

                            float xBasis, xFirst, yBasis, yFirst;
                            int pre = (int)((float)pixelX / controlPointVoxelSpacing.x);
                            float basis = (float)pixelX / controlPointVoxelSpacing.x - (float)pre;
                            GetBSplineBasisValue(basis, x - pre, &xBasis, &xFirst);
                            pre = (int)((float)pixelY / controlPointVoxelSpacing.y);
                            basis = (float)pixelY / controlPointVoxelSpacing.y - (float)pre;
                            GetBSplineBasisValue(basis, y - pre, &yBasis, &yFirst);
                            GetJacobianGradientValues2d(jacobianMatrix, 1.f, xFirst * yBasis, xBasis * yFirst, &foldingCorrection);
                        }
                    }
                }
            }
        }
        ApplyFoldingCorrection2d(controlPointGrid[tid], foldingCorrection, reorientation);
    }
}
/* *************************************************************** */
__global__ void CorrectFolding3d(float4 *controlPointGrid,
                                 cudaTextureObject_t jacobianDeterminantTexture,
                                 cudaTextureObject_t jacobianMatricesTexture,
                                 const int3 controlPointImageDims,
                                 const float3 controlPointVoxelSpacing,
                                 const unsigned controlPointNumber,
                                 const int3 referenceImageDims,
                                 const mat33 reorientation) {
    const unsigned tid = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < controlPointNumber) {
        const auto [x, y, z] = IndexToDims<true>(tid, controlPointImageDims);

        float3 foldingCorrection{};
        for (int pixelZ = Ceil<int>((z - 3) * controlPointVoxelSpacing.z); pixelZ < Ceil<int>((z + 1) * controlPointVoxelSpacing.z); ++pixelZ) {
            if (-1 < pixelZ && pixelZ < referenceImageDims.z) {
                for (int pixelY = Ceil<int>((y - 3) * controlPointVoxelSpacing.y); pixelY < Ceil<int>((y + 1) * controlPointVoxelSpacing.y); ++pixelY) {
                    if (-1 < pixelY && pixelY < referenceImageDims.y) {
                        for (int pixelX = Ceil<int>((x - 3) * controlPointVoxelSpacing.x); pixelX < Ceil<int>((x + 1) * controlPointVoxelSpacing.x); ++pixelX) {
                            if (-1 < pixelX && pixelX < referenceImageDims.x) {
                                int jacIndex = (pixelZ * referenceImageDims.y + pixelY) * referenceImageDims.x + pixelX;
                                float detJac = tex1Dfetch<float>(jacobianDeterminantTexture, jacIndex);
                                if (detJac <= 0.f) {
                                    float jacobianMatrix[9];
                                    jacIndex *= 9;
                                    jacobianMatrix[0] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[1] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[2] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[3] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[4] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[5] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[6] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[7] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex++);
                                    jacobianMatrix[8] = tex1Dfetch<float>(jacobianMatricesTexture, jacIndex);

                                    float xBasis, xFirst, yBasis, yFirst, zBasis, zFirst;
                                    int pre = (int)((float)pixelX / controlPointVoxelSpacing.x);
                                    float basis = (float)pixelX / controlPointVoxelSpacing.x - (float)pre;
                                    GetBSplineBasisValue(basis, x - pre, &xBasis, &xFirst);
                                    pre = (int)((float)pixelY / controlPointVoxelSpacing.y);
                                    basis = (float)pixelY / controlPointVoxelSpacing.y - (float)pre;
                                    GetBSplineBasisValue(basis, y - pre, &yBasis, &yFirst);
                                    pre = (int)((float)pixelZ / controlPointVoxelSpacing.z);
                                    basis = (float)pixelZ / controlPointVoxelSpacing.z - (float)pre;
                                    GetBSplineBasisValue(basis, z - pre, &zBasis, &zFirst);

                                    const float3 basisValue = {
                                        xFirst * yBasis * zBasis,
                                        xBasis * yFirst * zBasis,
                                        xBasis * yBasis * zFirst
                                    };
                                    GetJacobianGradientValues3d(jacobianMatrix, 1.f, basisValue.x, basisValue.y, basisValue.z, &foldingCorrection);
                                }
                            }
                        }
                    }
                }
            }
        }
        ApplyFoldingCorrection3d(controlPointGrid[tid], foldingCorrection, reorientation);
    }
}
/* *************************************************************** */
// Exact folding correction (CorrectFolding2d/3d) for a grid that is not aligned with the reference image
template<bool is3d>
__global__ void CorrectFoldingUnaligned(float4 *controlPointGrid,
                                        cudaTextureObject_t jacobianDeterminantTexture,
                                        cudaTextureObject_t jacobianMatricesTexture,
                                        const int3 controlPointImageDims,
                                        const unsigned controlPointNumber,
                                        const int3 referenceImageDims,
                                        const mat44 voxelToGrid,
                                        const mat44 gridToVoxel,
                                        const mat33 reorientation) {
    const unsigned tid = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < controlPointNumber) {
        const auto [x, y, z] = IndexToDims<is3d>(tid, controlPointImageDims);
        float3 foldingCorrection{};
        float2 foldingCorrection2d{};
        ForEachVoxelOfNode<is3d>(make_int3(x, y, z), referenceImageDims, voxelToGrid, gridToVoxel,
                                 [&](const int voxelIndex, const float *value, const float *first) {
            const float3 basisValues = make_float3(first[0] * value[1] * value[2], value[0] * first[1] * value[2],
                                                   value[0] * value[1] * first[2]);
            if (tex1Dfetch<float>(jacobianDeterminantTexture, voxelIndex) <= 0.f) {
                float jacobianMatrix[is3d ? 9 : 4];
                FetchJacobianMatrix<is3d>(jacobianMatricesTexture, voxelIndex, jacobianMatrix);
                if constexpr (is3d)
                    GetJacobianGradientValues3d(jacobianMatrix, 1.f, basisValues.x, basisValues.y, basisValues.z, &foldingCorrection);
                else GetJacobianGradientValues2d(jacobianMatrix, 1.f, basisValues.x, basisValues.y, &foldingCorrection2d);
            }
        });
        if constexpr (is3d)
            ApplyFoldingCorrection3d(controlPointGrid[tid], foldingCorrection, reorientation);
        else ApplyFoldingCorrection2d(controlPointGrid[tid], foldingCorrection2d, reorientation);
    }
}
/* *************************************************************** */
// Threads per block of VoxelCentricToNodeCentricUnalignedKernel
constexpr unsigned VoxelCentricToNodeCentricUnalignedThreads = 128;
/* *************************************************************** */
// Gradient of the control points of a grid with an affine extension, from the voxel-based gradient (not
// convolved), as reg_voxelCentricToNodeCentricUnaligned on the CPU: the B-spline sum of each control point
// over the voxels, reoriented by the transpose of reorientation. One block per control point: its threads
// share the voxels of the bounding box of the control point's support and their partial sums are added in a
// fixed order, so that the result does not depend on the scheduling
template<bool is3d>
__global__ void VoxelCentricToNodeCentricUnalignedKernel(float4 *nodeImageCuda,
                                                         const float4 *voxelImageCuda,
                                                         const int3 nodeImageDims,
                                                         const unsigned nodeNumber,
                                                         const int3 voxelImageDims,
                                                         const mat44 voxelToGrid,
                                                         const mat44 gridToVoxel,
                                                         const mat33 reorientation,
                                                         const float weight) {
    constexpr unsigned threads = VoxelCentricToNodeCentricUnalignedThreads;
    const unsigned nodeIndex = blockIdx.y * gridDim.x + blockIdx.x;
    if (nodeIndex >= nodeNumber) return;
    const auto [x, y, z] = IndexToDims<is3d>(nodeIndex, nodeImageDims);
    const int node[3] = { x, y, z };
    constexpr int dim = is3d ? 3 : 2;

    // Voxels mapped into [node-2, node+2) along each grid axis, bounded in the reference image
    float low[3] = { 0, 0, 0 }, high[3] = { 0, 0, 0 };
    for (int corner = 0; corner < (is3d ? 8 : 4); ++corner) {
        const float gridCorner[3] = { (float)(node[0] + ((corner & 1) ? 2 : -2)),
                                      (float)(node[1] + ((corner & 2) ? 2 : -2)),
                                      is3d ? (float)(node[2] + ((corner & 4) ? 2 : -2)) : 0.f };
        for (int a = 0; a < dim; ++a) {
            const float v = gridToVoxel.m[a][0] * gridCorner[0] + gridToVoxel.m[a][1] * gridCorner[1] +
                            gridToVoxel.m[a][2] * gridCorner[2] + gridToVoxel.m[a][3];
            if (corner == 0 || v < low[a]) low[a] = v;
            if (corner == 0 || v > high[a]) high[a] = v;
        }
    }
    const int imageSize[3] = { voxelImageDims.x, voxelImageDims.y, is3d ? voxelImageDims.z : 1 };
    int start[3] = { 0, 0, 0 }, count[3] = { 1, 1, 1 };
    for (int a = 0; a < dim; ++a) {
        start[a] = max(0, Floor<int>(low[a]) - 1);
        count[a] = max(0, min(imageSize[a] - 1, Ceil<int>(high[a]) + 1) - start[a] + 1);
    }

    float3 sum{};
    const int boxCount = count[0] * count[1] * count[2];
    for (int i = threadIdx.x; i < boxCount; i += threads) {
        const int voxel[3] = { start[0] + i % count[0], start[1] + (i / count[0]) % count[1], start[2] + i / (count[0] * count[1]) };
        float basis = 1.f;
        for (int a = 0; a < dim && basis != 0.f; ++a) {
            const float grid = voxelToGrid.m[a][0] * voxel[0] + voxelToGrid.m[a][1] * voxel[1] +
                               voxelToGrid.m[a][2] * voxel[2] + voxelToGrid.m[a][3];
            const int pre = Floor<int>(grid);
            const int index = node[a] - (pre - 1);
            float value = 0.f, first;
            if (0 <= index && index < 4)
                GetBSplineBasisValue(grid - pre, index, &value, &first);
            basis *= value;
        }
        if (basis == 0.f) continue;
        const float4 gradient = voxelImageCuda[(voxel[2] * imageSize[1] + voxel[1]) * imageSize[0] + voxel[0]];
        sum.x += basis * gradient.x;
        sum.y += basis * gradient.y;
        if constexpr (is3d) sum.z += basis * gradient.z;
    }

    __shared__ float3 partial[threads];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned stride = threads / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride)
            partial[threadIdx.x] = partial[threadIdx.x] + partial[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float total[3] = { partial[0].x, partial[0].y, partial[0].z };
        float reoriented[3] = { 0.f, 0.f, 0.f };
        for (int c = 0; c < dim; ++c) {
            for (int r = 0; r < dim; ++r)
                reoriented[c] += reorientation.m[r][c] * total[r];
            reoriented[c] *= weight;
        }
        nodeImageCuda[nodeIndex] = make_float4(reoriented[0], reoriented[1], reoriented[2], 0.f);
    }
}
/* *************************************************************** */
// pingPong: when false (default) the sampling position is read from the output buffer and the
// result written back in place (used for a standalone composition). When true the position is read
// from the lookup buffer via its texture (positions == lookup == the source field) and the result
// written to a distinct output buffer, so the scaling-and-squaring loop can alternate two buffers.
template<bool is3d, bool pingPong = false>
__device__ void DefFieldComposeKernel(float4 *deformationField,
                                      cudaTextureObject_t deformationFieldTexture,
                                      const int3 referenceImageDims,
                                      const mat44 affineMatrixB,
                                      const mat44 affineMatrixC,
                                      const int index) {
    // Extract the original voxel position
    float4 position = pingPong ? tex1Dfetch<float4>(deformationFieldTexture, index) : deformationField[index];

    if constexpr (is3d) {
        // Conversion from real position to voxel coordinate
        const float3 voxelPosition{
            position.x * affineMatrixB.m[0][0] + position.y * affineMatrixB.m[0][1] + position.z * affineMatrixB.m[0][2] + affineMatrixB.m[0][3],
            position.x * affineMatrixB.m[1][0] + position.y * affineMatrixB.m[1][1] + position.z * affineMatrixB.m[1][2] + affineMatrixB.m[1][3],
            position.x * affineMatrixB.m[2][0] + position.y * affineMatrixB.m[2][1] + position.z * affineMatrixB.m[2][2] + affineMatrixB.m[2][3]
        };

        // Linear interpolation
        const int3 ante = { Floor<int>(voxelPosition.x), Floor<int>(voxelPosition.y), Floor<int>(voxelPosition.z) };
        float relX[2], relY[2], relZ[2];
        relX[1] = voxelPosition.x - (float)ante.x; relX[0] = 1.f - relX[1];
        relY[1] = voxelPosition.y - (float)ante.y; relY[0] = 1.f - relY[1];
        relZ[1] = voxelPosition.z - (float)ante.z; relZ[0] = 1.f - relZ[1];

        position = make_float4(0.f, 0.f, 0.f, 0.f);
        for (short c = 0; c < 2; ++c) {
            for (short b = 0; b < 2; ++b) {
                const float tempBasis = relY[b] * relZ[c];
                for (short a = 0; a < 2; ++a) {
                    float4 deformation;
                    if (-1 < ante.x + a && ante.x + a < referenceImageDims.x &&
                        -1 < ante.y + b && ante.y + b < referenceImageDims.y &&
                        -1 < ante.z + c && ante.z + c < referenceImageDims.z) {
                        const int index = ((ante.z + c) * referenceImageDims.y + ante.y + b) * referenceImageDims.x + ante.x + a;
                        deformation = tex1Dfetch<float4>(deformationFieldTexture, index);
                    } else {
                        deformation = GetSlidedValues(ante.x + a, ante.y + b, ante.z + c, deformationFieldTexture, referenceImageDims, affineMatrixC);
                    }
                    const float basis = relX[a] * tempBasis;
                    position = position + basis * deformation;
                }
            }
        }
    } else {
        // Conversion from real position to voxel coordinate
        const float2 voxelPosition{
            position.x * affineMatrixB.m[0][0] + position.y * affineMatrixB.m[0][1] + affineMatrixB.m[0][3],
            position.x * affineMatrixB.m[1][0] + position.y * affineMatrixB.m[1][1] + affineMatrixB.m[1][3]
        };

        // Linear interpolation
        const int2 ante = { Floor<int>(voxelPosition.x), Floor<int>(voxelPosition.y) };
        float relX[2], relY[2];
        relX[1] = voxelPosition.x - (float)ante.x; relX[0] = 1.f - relX[1];
        relY[1] = voxelPosition.y - (float)ante.y; relY[0] = 1.f - relY[1];

        position = make_float4(0.f, 0.f, 0.f, 0.f);
        for (short b = 0; b < 2; ++b) {
            for (short a = 0; a < 2; ++a) {
                float4 deformation;
                if (-1 < ante.x + a && ante.x + a < referenceImageDims.x &&
                    -1 < ante.y + b && ante.y + b < referenceImageDims.y) {
                    const int index = (ante.y + b) * referenceImageDims.x + ante.x + a;
                    deformation = tex1Dfetch<float4>(deformationFieldTexture, index);
                } else {
                    deformation = GetSlidedValues(ante.x + a, ante.y + b, deformationFieldTexture, referenceImageDims, affineMatrixC);
                }
                const float basis = relX[a] * relY[b];
                position = position + basis * deformation;
            }
        }
    }

    deformationField[index] = position;
}
/* *************************************************************** */
template<bool is3d>
struct Basis1st {
    float x[27], y[27], z[27];
};
template<>
struct Basis1st<false> {
    float x[9], y[9];
};
/* *************************************************************** */
template<bool is3d>
__device__ static mat33 CreateDisplacementMatrix(const int index,
                                                 cudaTextureObject_t controlPointGridTexture,
                                                 const int3& cppDims,
                                                 const Basis1st<is3d>& basis,
                                                 const mat33& reorientation) {
    const auto [x, y, z] = IndexToDims<is3d>(index, cppDims);
    if (x < 1 || x >= cppDims.x - 1 || y < 1 || y >= cppDims.y - 1 ||
        (is3d && (z < 1 || z >= cppDims.z - 1))) return {};

    mat33 matrix{};
    if constexpr (is3d) {
        for (int c = -1, basInd = 0; c < 2; c++) {
            const int zInd = (z + c) * cppDims.y;
            for (int b = -1; b < 2; b++) {
                const int yInd = (zInd + y + b) * cppDims.x;
                for (int a = -1; a < 2; a++, basInd++) {
                    const int index = yInd + x + a;
                    const float4 splineCoeff = tex1Dfetch<float4>(controlPointGridTexture, index);

                    matrix.m[0][0] += basis.x[basInd] * splineCoeff.x;
                    matrix.m[1][0] += basis.y[basInd] * splineCoeff.x;
                    matrix.m[2][0] += basis.z[basInd] * splineCoeff.x;

                    matrix.m[0][1] += basis.x[basInd] * splineCoeff.y;
                    matrix.m[1][1] += basis.y[basInd] * splineCoeff.y;
                    matrix.m[2][1] += basis.z[basInd] * splineCoeff.y;

                    matrix.m[0][2] += basis.x[basInd] * splineCoeff.z;
                    matrix.m[1][2] += basis.y[basInd] * splineCoeff.z;
                    matrix.m[2][2] += basis.z[basInd] * splineCoeff.z;
                }
            }
        }
    } else {
        matrix.m[2][2] = 1;
        for (int b = -1, basInd = 0; b < 2; b++) {
            const int yInd = (y + b) * cppDims.x;
            for (int a = -1; a < 2; a++, basInd++) {
                const int index = yInd + x + a;
                const float4 splineCoeff = tex1Dfetch<float4>(controlPointGridTexture, index);

                matrix.m[0][0] += basis.x[basInd] * splineCoeff.x;
                matrix.m[1][0] += basis.y[basInd] * splineCoeff.x;

                matrix.m[0][1] += basis.x[basInd] * splineCoeff.y;
                matrix.m[1][1] += basis.y[basInd] * splineCoeff.y;
            }
        }
    }
    // Convert from mm to voxel (float-accumulate multiply, matching the CPU oracle)
    matrix = NiftiMat33Mul(reorientation, matrix);
    // Removing the rotation component
    const mat33 r = Mat33Inverse(Mat33Polar(matrix));
    matrix = NiftiMat33Mul(r, matrix);
    // Convert to displacement
    matrix.m[0][0]--; matrix.m[1][1]--;
    if constexpr (is3d) matrix.m[2][2]--;
    return matrix;
}
/* *************************************************************** */
/** @brief Derivative of the linear energy at one control point, with respect to the coefficient
 * matrix the first-order basis contracts against.
 *
 * The energy removes the rotation by polar decomposition, M = R P, and sums the squared entries of
 * P - I. P's eigenvalues are M's singular values, so that is sum_i (sigma_i - 1)^2, and with
 * d(sigma_i)/dM = u_i v_i^T the derivative collapses to
 *
 *     dE/dM = U diag(2(sigma_i - 1)) V^T = 2 (M - R)
 *
 * which needs nothing the energy did not already compute. M = reorientation * G, so the derivative
 * with respect to G - the quantity linear in the control point coefficients - is
 * reorientation^T dE/dM. Mirrors reg_linearEnergyGradientWrtMatrix on the CPU side.
 */
template<bool is3d>
__device__ static mat33 CreateLinearEnergyGradientMatrix(const int index,
                                                         cudaTextureObject_t controlPointGridTexture,
                                                         const int3& cppDims,
                                                         const Basis1st<is3d>& basis,
                                                         const mat33& reorientation) {
    const auto [x, y, z] = IndexToDims<is3d>(index, cppDims);
    if (x < 1 || x >= cppDims.x - 1 || y < 1 || y >= cppDims.y - 1 ||
        (is3d && (z < 1 || z >= cppDims.z - 1))) return {};

    // The rotation-removed displacement, and the rotation that removing it used
    mat33 matrix{};
    if constexpr (is3d) {
        for (int c = -1, basInd = 0; c < 2; c++) {
            const int zInd = (z + c) * cppDims.y;
            for (int b = -1; b < 2; b++) {
                const int yInd = (zInd + y + b) * cppDims.x;
                for (int a = -1; a < 2; a++, basInd++) {
                    const float4 splineCoeff = tex1Dfetch<float4>(controlPointGridTexture, yInd + x + a);
                    matrix.m[0][0] += basis.x[basInd] * splineCoeff.x;
                    matrix.m[1][0] += basis.y[basInd] * splineCoeff.x;
                    matrix.m[2][0] += basis.z[basInd] * splineCoeff.x;
                    matrix.m[0][1] += basis.x[basInd] * splineCoeff.y;
                    matrix.m[1][1] += basis.y[basInd] * splineCoeff.y;
                    matrix.m[2][1] += basis.z[basInd] * splineCoeff.y;
                    matrix.m[0][2] += basis.x[basInd] * splineCoeff.z;
                    matrix.m[1][2] += basis.y[basInd] * splineCoeff.z;
                    matrix.m[2][2] += basis.z[basInd] * splineCoeff.z;
                }
            }
        }
    } else {
        matrix.m[2][2] = 1;
        for (int b = -1, basInd = 0; b < 2; b++) {
            const int yInd = (y + b) * cppDims.x;
            for (int a = -1; a < 2; a++, basInd++) {
                const float4 splineCoeff = tex1Dfetch<float4>(controlPointGridTexture, yInd + x + a);
                matrix.m[0][0] += basis.x[basInd] * splineCoeff.x;
                matrix.m[1][0] += basis.y[basInd] * splineCoeff.x;
                matrix.m[0][1] += basis.x[basInd] * splineCoeff.y;
                matrix.m[1][1] += basis.y[basInd] * splineCoeff.y;
            }
        }
    }
    matrix = NiftiMat33Mul(reorientation, matrix);

    const mat33 rotation = Mat33Polar(matrix);
    mat33 dEdMatrix{};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            dEdMatrix.m[r][c] = 2.f * (matrix.m[r][c] - rotation.m[r][c]);
    if constexpr (!is3d) {
        // The value sums the upper-left 2x2 block only, so the out-of-plane scaling the reorientation
        // introduces has to be left out of the derivative as well
        dEdMatrix.m[0][2] = dEdMatrix.m[1][2] = 0;
        dEdMatrix.m[2][0] = dEdMatrix.m[2][1] = dEdMatrix.m[2][2] = 0;
    }

    // reorientation^T * dEdMatrix
    mat33 dEdG{};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) {
            float sum = 0;
            for (int k = 0; k < 3; ++k)
                sum += reorientation.m[k][r] * dEdMatrix.m[k][c];
            dEdG.m[r][c] = sum;
        }
    return dEdG;
}
/* *************************************************************** */
} // namespace NiftyReg::Cuda
/* *************************************************************** */
