/**
 * @file _reg_localTrans_jac.h
 * @brief Library that contains local deformation related functions
 * @author Marc Modat
 * @date 23/12/2015
 *
 * Copyright (c) 2015-2018, University College London
 * Copyright (c) 2018, NiftyReg Developers.
 * All rights reserved.
 * See the LICENSE.txt file in the nifty_reg root folder
 *
 */

#pragma once

#include "_reg_localTrans.h"

/* *************************************************************** */
/** @brief Compute the Jacobian determinant map using a cubic b-spline
 * @param controlPointGridImage Image that contains the transformation
 * parametrisation.
 * @param jacobianImage Image that will be populated with the determinant
 * of the Jacobian matrix of the transformation at every voxel position.
 */
void reg_spline_GetJacobianMap(nifti_image *controlPointGridImage,
                               nifti_image *jacobianImage);
/* *************************************************************** */
/** @brief Compute the Jacobian determinant based penalty term, i.e. the
 * mean of log(det)^2. The determinants are those of inv(A)·J, A being the
 * voxel-to-world matrix of the grid and J the spline derivatives.
 * @param controlPointGridImage Image that contains the transformation
 * parametrisation.
 * @param referenceImage Image that defines the space of the deformation
 * field for the transformation
 * @param approx Average over the interior control points if the value is
 * set to true; over every reference voxel if the value is set to false.
 * @return The penalty value; NaN if any determinant is negative, infinite
 * if one is zero
 */
double reg_spline_getJacobianPenaltyTerm(nifti_image *controlPointGridImage,
                                         nifti_image *referenceImage,
                                         bool approx,
                                         bool useHeaderInformation=false);
/* *************************************************************** */
/** @brief Compute the gradient at every control point position of the
 * Jacobian determinant based penalty term
 * @param controlPointGridImage Image that contains the transformation
 * parametrisation.
 * @param referenceImage Image that defines the space of the deformation
 * field for the transformation
 * @param gradientImage Image of similar size than the control point
 * grid and that contains the gradient of the objective function.
 * The gradient of the Jacobian determinant based penalty term is added
 * to the current values
 * @param weight The added values are the gradient, with respect to the
 * control point positions in mm, of weight times the value returned by
 * reg_spline_getJacobianPenaltyTerm with the same approx flag
 * @param approx Use the interior control points if the value is set to
 * true; every reference voxel if the value is set to false.
 */
void reg_spline_getJacobianPenaltyTermGradient(nifti_image *controlPointGridImage,
                                               nifti_image *referenceImage,
                                               nifti_image *gradientImage,
                                               float weight,
                                               bool approx,
                                               bool useHeaderInformation=false);
/* *************************************************************** */
/** @brief Compute the Jacobian matrix at every voxel position
 * using a cubic b-spline parametrisation. This function does require
 * the control point grid to perfectly overlay the reference image.
 * @param referenceImage Image that defines the space of the deformation
 * field
 * @param controlPointGridImage Control point grid position that defines
 * the cubic B-Spline parametrisation
 * @param jacobianImage Array that is filled with the Jacobian matrices
 * for every voxel.
 */
void reg_spline_GetJacobianMatrix(nifti_image *referenceImage,
                                  nifti_image *controlPointGridImage,
                                  mat33 *jacobianImage);
/* *************************************************************** */
/** @brief Correct the folding in the transformation parametrised through
 * cubic B-Spline
 * @param controlPointGridImage Image that contains the cubic B-Spline
 * parametrisation
 * @param referenceImage Image that defines the space of the transformation
 * @param approx Use the determinants at the interior control points
 * (approx==true) or at every reference voxel (approx==false)
 * @return If no determinant is negative, the grid is left unchanged and
 * the value of reg_spline_getJacobianPenaltyTerm is returned. Otherwise
 * every control point that influences a negative or zero determinant
 * moves by 0.2 mm along the steepest increase of the sum of those
 * determinants, and NaN is returned so that the caller evaluates the grid
 * again.
 */
double reg_spline_correctFolding(nifti_image *controlPointGridImage,
                                 nifti_image *referenceImage,
                                 bool approx);
/* *************************************************************** */
/** @brief Compute the Jacobian determinant at every voxel position
 * from a deformation field. A linear interpolation is
 * assumed
 * @param deformationField Image that contains a deformation field
 * @param jacobianImage This image will be fill with the Jacobian
 * determinant of the transformation of every voxel.
 */
void reg_defField_getJacobianMap(nifti_image *deformationField,
                                 nifti_image *jacobianImage);
/* *************************************************************** */
/** @brief Compute the Jacobian matrix at every voxel position
 * from a deformation field. A linear interpolation is
 * assumed
 * @param deformationField Image that contains a deformation field
 * @param jacobianMatrices This array will be fill with the Jacobian
 * matrices of the transformation of every voxel.
 */
void reg_defField_getJacobianMatrix(nifti_image *deformationField,
                                    mat33 *jacobianMatrices);
/* *************************************************************** */
/** @brief This function computed Jacobian matrices by integrating
 * the velocity field
 * @param referenceImage Image that defines the space of the deformation
 * field
 * @param velocityFieldImage Image that contains a velocity field
 * parametrised using a grid of control points
 * @param jacobianMatrices Array of matrices that will be filled with
 * the Jacobian matrices of the transformation
 */
int reg_defField_GetJacobianMatFromFlowField(mat33* jacobianMatrices,
                                             nifti_image *flowFieldImage);
int reg_spline_GetJacobianMatFromVelocityGrid(mat33* jacobianMatrices,
                                              nifti_image *velocityGridImage,
                                              nifti_image *referenceImage);
/* *************************************************************** */
/** @brief This function computed a Jacobian determinant map by integrating
 * the velocity grid
 * @param jacobianDetImage This image will be filled with the Jacobian
 * determinants of every voxel.
 * @param velocityFieldImage Image that contains a velocity field
 * parametrised using a grid of control points
 */
int reg_defField_GetJacobianDetFromFlowField(nifti_image *jacobianDetImage,
                                             nifti_image *flowFieldImage);
int reg_spline_GetJacobianDetFromVelocityGrid(nifti_image *jacobianDetImage,
                                              nifti_image *velocityGridImage);
/* *************************************************************** */
