/**
 * @file _reg_localTrans.h
 * @brief Library that contains local deformation related functions
 * @author Marc Modat
 * @date 25/03/2009
 *
 * Created by Marc Modat on 25/03/2009.
 *  Copyright (c) 2009-2018, University College London
 *  Copyright (c) 2018, NiftyReg Developers.
 *  All rights reserved.
 * See the LICENSE.txt file in the nifty_reg root folder
 *
 * The reg_defFieldInvert function has been initially written by
 * Marcel van Herk (CMIC / NKI / AVL)
 */

#pragma once

#include "_reg_globalTrans.h"
#include "_reg_splineBasis.h"
#include <vector>

/* *************************************************************** */
/* ****              CUBIC SPLINE BASED FUNCTIONS             **** */
/* *************************************************************** */
/* *************************************************************** */
/** @brief Generate a control point grid image based on the dimension of a
 * reference image and on a spacing.
 * The function set the qform and sform code to overlay the reference
 * image.
 * @param controlPointGridImage The resulting control point grid will be
 * store in this pointer
 * @param referenceImage Reference image which dimension will be used to
 * define the control point grid image space
 * @param spacing Control point spacing along each axis
 */
template <class DataType>
void reg_createControlPointGrid(NiftiImage& controlPointGridImage,
                                const NiftiImage& referenceImage,
                                const float *spacing);

template <class DataType>
void reg_createSymmetricControlPointGrids(NiftiImage& forwardGridImage,
                                          NiftiImage& backwardGridImage,
                                          const NiftiImage& referenceImage,
                                          const NiftiImage& floatingImage,
                                          const mat44 *forwardAffineTrans,
                                          const float *spacing);
/* *************************************************************** */
/** @brief Create a deformation field given a provided reference image.
* @param deformationFieldImage Pointer to the newly created deformation
* field
* @param referenceImage Image used to specify the deformation field
* size and orientation.
*/
template <class DataType>
void reg_createDeformationField(NiftiImage& deformationFieldImage,
                                const nifti_image *referenceImage);
/* *************************************************************** */
/** @brief Compute a dense deformation field in the space of a reference
 * image from a grid of control point.
 * @param controlPointGridImage Control point grid that contains the deformation
 * parametrisation
 * @param deformationField Output image that will be populated with the deformation field
 * @param mask Array that contains the a mask. Any voxel with a positive value is included
 * into the mask
 * @param composition A composition scheme is used if this value is set to true,
 * the deformation is starting from a blank grid otherwise.
 * @param bspline A cubic B-Spline scheme is used if the value is set to true,
 * a cubic spline scheme is used otherwise (interpolant spline).
 */
void reg_spline_getDeformationField(nifti_image *controlPointGridImage,
                                    nifti_image *deformationField,
                                    int *mask = nullptr,
                                    bool composition = false,
                                    bool bspline = true,
                                    bool forceNoLut = false);
/* *************************************************************** */
/** @brief Upsample an image from voxel space to node space using
 * millimetre correspondences, for a grid aligned with the voxel image: each
 * node takes the value of the voxel image at its position, after the voxel
 * image has been convolved with the grid's B-spline kernel. A grid with an
 * affine extension is not aligned with the voxel image and is refused: use
 * reg_voxelCentricToNodeCentricUnaligned on the unconvolved image instead.
 * @param nodeImage This image is a coarse representation of the
 * transformation (typically a grid of control point). This image
 * values are going to be updated
 * @param voxelImage This image contains a dense representation
 * if the transformation (typically a voxel-based gradient)
 * @param weight The values from used to update the node image
 * will be multiplied by the weight
 * @param update The values in node image will be incremented if
 * update is set to true; a blank node image is considered otherwise
 */
void reg_voxelCentricToNodeCentric(nifti_image *nodeImage,
                                   nifti_image *voxelImage,
                                   float weight,
                                   bool update,
                                   const mat44 *voxelToMillimetre = nullptr);
/* *************************************************************** */
/** @brief Gradient with respect to the control points of a grid with an
 * affine extension, from the voxel-based gradient (not convolved). Such a
 * grid deforms a voxel x into ext[1] * S(ext[0] * x), S being the spline, so
 * the gradient of control point n is ext[1]^T times the sum over the voxels
 * of its B-spline basis value at the voxel's grid position times the
 * voxel-based gradient, reoriented from voxel to millimetre.
 * @param nodeImage Control point grid gradient, overwritten
 * @param voxelImage Voxel-based gradient, on the reference image grid
 * @param weight Factor applied to the gradient
 * @param voxelToMillimetre Matrix the voxel-based gradient is expressed in
 * (the floating image's world-to-voxel matrix); identity if nullptr
 */
void reg_voxelCentricToNodeCentricUnaligned(nifti_image *nodeImage,
                                            nifti_image *voxelImage,
                                            float weight,
                                            const mat44 *voxelToMillimetre = nullptr);
/* *************************************************************** */
/** @brief Matrix from the reference image voxel indices to the grid voxel indices, through the world
 * and through the grid's first affine extension when it has one. Grids from velocity
 * registrations initialised with an affine carry the affine split in two halves around the spline, so
 * that such a grid is not aligned with the reference image even when their headers agree.
 * @param controlPointGridImage Control point grid
 * @param referenceImage Image whose voxels are mapped into the grid
 */
mat44 reg_spline_getReferenceVoxelToGridMatrix(const nifti_image *controlPointGridImage,
                                               const nifti_image *referenceImage);
/* *************************************************************** */
/** @brief Reference voxels within the support of the control point node, on a grid that is not
 * necessarily aligned with the reference image, with that control point's cubic B-spline basis values
 * and derivatives at each of them: for the k-th voxel, voxelIndices[k] is its index, and values[3k+a]
 * and firsts[3k+a] the basis value and derivative along grid axis a (values[3k+2] = 1 and
 * firsts[3k+2] = 0 in 2D). The vectors are overwritten.
 * A voxel at grid position u (voxelToGrid, from reg_spline_getReferenceVoxelToGridMatrix) depends on the
 * control points floor(u)-1 .. floor(u)+2 along each axis, so the voxels to visit are those mapped into
 * [node-2, node+2): the bounding box of that region in the reference image is scanned and each voxel is
 * checked. The positions are computed in single precision, as in reg_cubic_spline_jacobian2D/3D, so that
 * each voxel is matched with the same control points as there.
 * @return The number of voxels
 */
template<class DataType>
size_t reg_spline_getVoxelsOfNode(const nifti_image *referenceImage,
                                  const mat44& voxelToGrid,
                                  const mat44& gridToVoxel,
                                  const int node[3],
                                  const bool is3d,
                                  std::vector<size_t>& voxelIndices,
                                  std::vector<DataType>& values,
                                  std::vector<DataType>& firsts);
/* *************************************************************** */
/** @brief Refine a grid of control points
 * @param referenceImage Image that defined the space of the reference
 * image
 * @param controlPointGridImage This control point grid will be refined
 * by dividing the control point spacing by a ratio of 2
 */
void reg_spline_refineControlPointGrid(nifti_image *controlPointGridImage,
                                       nifti_image *referenceImage = nullptr);
/* *************************************************************** */
/** @brief Preforms the composition of two deformation fields
 * The deformation field image is applied to the second image:
 * dfToUpdate. Both images are expected to contain deformation
 * field.
 * @param deformationField Image that contains the deformation field
 * that will be applied
 * @param dfToUpdate Image that contains the deformation field that
 * is being updated
 * @param mask Mask overlaid on the dfToUpdate field where only voxel
 * within the mask will be updated. All positive values in the mask
 * are considered as belonging to the mask.
 * @param positionField Optional field supplying the lookup positions. When null (default) the
 * positions are read from dfToUpdate (in-place composition). When provided, the positions are
 * read from it and the result written to dfToUpdate, so the source and destination fields never
 * alias - used by the scaling-and-squaring loop to ping-pong between two buffers instead of
 * copying the field back after every step. positionField must share dfToUpdate's geometry.
 */
void reg_defField_compose(const nifti_image *deformationField,
                          nifti_image *dfToUpdate,
                          const int *mask,
                          const nifti_image *positionField = nullptr);
/* *************************************************************** */
/** @brief Compute the inverse of a deformation field
 * @author Marcel van Herk (CMIC / NKI / AVL)
 * @param inputDeformationField Image that contains the deformation
 * field to invert.
 * @param outputDeformationField Image that will contains the inverse
 * of the input deformation field
 * @param tolerance Tolerance value for the optimisation. Set to nan
 * for the default value.
 */
void reg_defFieldInvert(nifti_image *inputDeformationField,
                        nifti_image *outputDeformationField,
                        float tolerance);
/* *************************************************************** */
void reg_defField_getDeformationFieldFromFlowField(nifti_image *flowFieldImage,
                                                   nifti_image *deformationFieldImage,
                                                   const bool updateStepNumber);
/* *************************************************************** */
/** @brief The deformation field (img2) is computed by integrating
 * a velocity Grid (img1)
 * @param velocityFieldImage Image that contains a velocity field
 * parametrised using a grid of control points
 * @param deformationFieldImage Deformation field image that will
 * be filled using the exponentiation of the velocity field.
 */
void reg_spline_getDefFieldFromVelocityGrid(nifti_image *velocityFieldGrid,
                                            nifti_image *deformationFieldImage,
                                            const bool updateStepNumber);
/* *************************************************************** */
void reg_spline_getIntermediateDefFieldFromVelGrid(NiftiImage& velocityFieldGrid,
                                                   NiftiImage deformationFields[]);
/* *************************************************************** */
void reg_spline_getFlowFieldFromVelocityGrid(nifti_image *velocityFieldGrid,
                                             nifti_image *flowField);
/* *************************************************************** */
