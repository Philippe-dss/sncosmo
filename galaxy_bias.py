from tqdm import trange
import numpy as np
npz_file = np.load('PROPERTIES_low_mass.npz')
# Load the data into numpy arrays
ra, dec, mstars, mstarsdot, zc, R_IA = (npz_file['ra']-180.) * np.pi / 180., npz_file['dec'] * np.pi / 180., npz_file['mstars'][:,0], npz_file['mstardot'][:,0], npz_file['zc'], npz_file['R_IA']*3.e-9
i_arr = zc * np.cos(ra) * np.cos(dec)
j_arr = zc * np.sin(ra) * np.cos(dec)
k_arr = zc * np.sin(dec)

class GridPoint:
    G = 6.67430e-11  # Gravitational constant in m^3 kg^-1 s^-2
    mpc = 3.085677581491367e22  # Mpc in meters, for conversion
    def __init__(
            self, i_min, i_max, j_min, j_max, k_min, k_max,
            mstar=0, R_IA=0, classification='None',
        ):
        self.i_min = i_min
        self.j_min = j_min
        self.k_min = k_min

        self.i_max = i_max
        self.j_max = j_max
        self.k_max = k_max

        self.i = (i_max + i_min) / 2. 
        self.j = (j_max + j_min) / 2. 
        self.k = (k_max + k_min) / 2. 

        self.mstar = mstar
        self.R_IA = R_IA
        self.classification = classification
        self.grav_pot = np.pi# indicator that something is weird
    #
    def get_i(self):
        return self.i
    def get_j(self):
        return self.j
    def get_k(self):
        return self.k
    def get_mstar(self):
        return self.mstar
    def get_R_IA(self):
        return self.R_IA
    def get_i_min(self):
        return self.i_min
    def get_j_min(self):
        return self.j_min
    def get_k_min(self):
        return self.k_min
    def get_i_max(self):
        return self.i_max
    def get_j_max(self):
        return self.j_max
    def get_k_max(self):
        return self.k_max
    
    def change_mstar(self, mstar):
        """
        Change the mass of the grid point.
        """
        self.mstar = mstar
        return None
    
    def change_grav_pot(self, grav_pot):
        """
        Change the gravitational potential of the grid point.
        """
        self.grav_pot = grav_pot
        return None
    
    def get_grav_pot(self):
        """
        Get the gravitational potential of the grid point.
        """
        return self.grav_pot
    def add_to_mstar(self, mstar):
        """
        Add to the mass of the grid point.
        """
        self.mstar += mstar
        return None
    
    def change_R_IA(self, R_IA):
        """
        Change the R_IA of the grid point.
        """
        self.R_IA = R_IA
        return None

    def get_cartesian_coordinates(self):
        return self.i, self.j, self.k
    
    
    def distance_to_point(self, point):
        """
        Calculate the distance from the current point to another point in Cartesian coordinates.
        """
        mpc = GridPoint.mpc  # Mpc in meters, for conversion
        return np.sqrt(
            (self.i - point.i)**2 + 
            (self.j - point.j)**2 + 
            (self.k - point.k)**2
        ) * 31.66359380 * mpc# to make them units of Mpc. This also penalises length more than it did before (09/07)
    
    def nb_grid_points_to_point(self, point):
        """
        Calculate the distance from the current point to another point in Cartesian coordinates.
        """
        #mpc = GridPoint.mpc  # Mpc in meters, for conversion
        return np.sqrt(
            (self.i - point.i)**2 + 
            (self.j - point.j)**2 + 
            (self.k - point.k)**2
        )# * 31.66359380 * mpc# to make them units of Mpc. This also penalises length more than it did before (09/07)
    
    def define_classification(self, s='None'):
        """
        Define the classification of the grid point.
        This can be used to classify the point based on its properties.
        """
        self.classification = s
        return None
    #
#

class CartesianGridding:
    G = 6.67430e-11  # Gravitational constant in m^3 kg^-1 s^-2
    def __init__(
            self, i_min, i_max, j_min, j_max, k_min, k_max,
            num_steps_i:int=1,
            num_steps_j:int=1,
            num_steps_k:int=1,
            #i=i, j=j, k=k, mstar=mstars, R_IA=R_IA,
            ):
        
        # Storing the grid limits and number of steps:
        self.i_min = i_min
        self.i_max = i_max
        self.j_min = j_min
        self.j_max = j_max
        self.k_min = k_min
        self.k_max = k_max

        # Storing the gridding
        self.i_array = np.linspace(i_min, i_max, num_steps_i+1)
        self.j_array = np.linspace(j_min, j_max, num_steps_j+1)
        self.k_array = np.linspace(k_min, k_max, num_steps_k+1)

        self.num_i = num_steps_i
        self.num_j = num_steps_j
        self.num_k = num_steps_k

        self.resolution_i = (i_max - i_min) / num_steps_i
        self.resolution_j = (j_max - j_min) / num_steps_j
        self.resolution_k = (k_max - k_min) / num_steps_k

        # Now, make the base tensor array (i, j, k):
        self.tensor = np.array( [ 

            [ [GridPoint(1e100,0,0,0,0,0,0,0)] * num_steps_k ] * num_steps_j

         ] * num_steps_i)
        # 
        assert np.shape(self.tensor) == (num_steps_i, num_steps_j, num_steps_k)

        for idx_i in trange( num_steps_i ):
            for idx_j in range( num_steps_j ):
                for idx_k in range( num_steps_k ):
                    # indices = (i >= self.i_array[idx_i]) & (i < self.i_array[idx_i+1]) &\
                    #     (j >= self.j_array[idx_j]) & (j < self.j_array[idx_j+1]) &\
                    #     (k >= self.k_array[idx_k]) & (k < self.k_array[idx_k+1])
                    # m_in_grid = mstar[indices]
                    # R_IA_in_grid = R_IA[indices]
                    self.tensor[idx_i, idx_j, idx_k] = GridPoint(
                        self.i_array[idx_i], self.i_array[idx_i+1],
                        self.j_array[idx_j], self.j_array[idx_j+1],
                        self.k_array[idx_k], self.k_array[idx_k+1],
                        # mstar = m_in_grid.sum(), R_IA = R_IA_in_grid.sum()
                    )
        #        # Now, we have a tensor of GridPoint objects, each representing a grid point
        #        # with its own i, j, k coordinates and properties.
    #

    def get_grid_point(self, i, j, k):
        """
        Get the grid point at the specified i, j, k coordinates.
        """
        idx_i = int((i - self.i_min) / self.resolution_i)
        #print(idx_i)
        idx_j = int((j - self.j_min) / self.resolution_j)
        idx_k = int((k - self.k_min) / self.resolution_k)
        
        if idx_i < 0 or idx_i >= self.num_i or \
            idx_j < 0 or idx_j >= self.num_j or \
            idx_k < 0 or idx_k >= self.num_k:
            raise IndexError("Grid point out of bounds")
        
        return self.tensor[idx_i, idx_j, idx_k]
    #

    def include_mass(self, mstar=mstars, catalogue_i=i_arr, catalogue_j=j_arr, catalogue_k=k_arr):
        """
        For each grid point, create the GridPoint attribute '.mstar' for each point.
        """
        for k_idx, mass in enumerate(mstar):
            idx_i = int((catalogue_i[k_idx] - self.i_min) / self.resolution_i)
            idx_j = int((catalogue_j[k_idx] - self.j_min) / self.resolution_j)
            idx_k = int((catalogue_k[k_idx] - self.k_min) / self.resolution_k)

            if idx_i < 0 or idx_i >= self.num_i or \
                idx_j < 0 or idx_j >= self.num_j or \
                idx_k < 0 or idx_k >= self.num_k:
                continue # As it's not in gridding
                #print(idx_i, idx_j, idx_k, self.i_min, self.i_max, self.j_min, self.j_max, self.k_min, self.k_max)
                #raise IndexError("Grid point out of bounds for mass inclusion")
            
            # Update the mass of the grid point:
            self.tensor[idx_i, idx_j, idx_k].add_to_mstar(mass)
        return None

    #

    def get_local_gravit_pot(self, i, j, k):
        """
        Get the local gravitational potential at the specified i, j, k coordinates.
        Φ = -G * Σ (m / r)
        where m is the mass of the point and r is the distance to the point.
        """
        s = 0.
        point = self.get_grid_point(i, j, k)

        arrayed_tensor = self.tensor.flatten()
        
        # Remove the points with 0 mass:
        bool_arrayed_tensor = [k for k in range(len(arrayed_tensor)) if (arrayed_tensor[k].get_mstar() > 0)]
        arrayed_tensor_clean = arrayed_tensor[bool_arrayed_tensor]

        # distances = np.array([point.distance_to_point(pt) for pt in arrayed_tensor_clean])
        # return np.sum(
        #     -arrayed_tensor_clean.get_mstar() / distances
        # )
        for idx in range(len(arrayed_tensor_clean)):
            dist = point.distance_to_point(arrayed_tensor_clean[idx])
            if dist == 0:
                continue
            #s -= CartesianGridding.G * arrayed_tensor_clean[idx].get_mstar() / dist
            s -= arrayed_tensor_clean[idx].get_mstar() / dist
        return s
    #
    def amend_get_local_gravit_pot(self, i, j, k, scale=6):
        """
        Get the local gravitational potential at the specified i, j, k coordinates.
        Φ = -G * Σ (m / r)
        where m is the mass of the point and r is the distance to the point.
        """
        s = 0.
        point = self.get_grid_point(i, j, k)

        arrayed_tensor = self.tensor.flatten()
        
        # Remove the points with 0 mass:
        # bool_arrayed_tensor = [
        #     k for k in range(len(arrayed_tensor))\
        #         if ((arrayed_tensor[k].get_mstar() > 0) & (
        #             arrayed_tensor[k].nb_grid_points_to_point(point) < scale * self.resolution_i
        #         ))
        #     ]
        bool_arrayed_tensor = [
            k for k in range(len(arrayed_tensor))\
                if (
                    arrayed_tensor[k].nb_grid_points_to_point(point) < scale * self.resolution_i
                )
            ]
        arrayed_tensor_clean = arrayed_tensor[bool_arrayed_tensor]

        # distances = np.array([point.distance_to_point(pt) for pt in arrayed_tensor_clean])
        # return np.sum(
        #     -arrayed_tensor_clean.get_mstar() / distances
        # )
        for idx in range(len(arrayed_tensor_clean)):
            dist = point.distance_to_point(arrayed_tensor_clean[idx])
            if dist == 0:
                continue
            s -= arrayed_tensor_clean[idx].get_mstar() / dist
            #s -= CartesianGridding.G * arrayed_tensor_clean[idx].get_mstar() / dist
        return s
    #

    def get_local_stress_tensor(self, i, j, k):
        """
        Get the local shear-stress tensor at the specified i, j, k coordinates.
        
        NOTE: We will not accept indices that are 2 boxes away from the edge of the grid.
        This is to avoid edge effects and ensure that we have enough points to calculate the stress tensor
        components.
        
        """
        # Check the indices are within two grid points of the edges:
        if (i < self.i_min + 2 * self.resolution_i or
            i > self.i_max - 2 * self.resolution_i or
            j < self.j_min + 2 * self.resolution_j or
            j > self.j_max - 2 * self.resolution_j or
            k < self.k_min + 2 * self.resolution_k or
            k > self.k_max - 2 * self.resolution_k):
            raise IndexError("Grid point out of bounds for stress tensor calculation")
        
        # Initialize the stress tensor components:
        stress_tensor = np.zeros((3, 3))
        
        point = self.get_grid_point(i, j, k)
        if point.get_grav_pot() == 0:
            local_grav_pot = self.get_local_gravit_pot(i, j, k)
        else:
            local_grav_pot = point.get_grav_pot()

        
        # Calculate the local gravitational potential at the surrounding points

        point_i_minus2 = self.get_grid_point(i - 2 * self.resolution_i, j, k)
        if point_i_minus2.get_grav_pot() == np.pi:
            grav_pot_i_minus2 = self.get_local_gravit_pot(i - 2 * self.resolution_i, j, k)
        else:
            grav_pot_i_minus2 = point_i_minus2.get_grav_pot()
        #
        point_i_plus2 = self.get_grid_point(i + 2 * self.resolution_i, j, k)
        if point_i_plus2.get_grav_pot() == np.pi:
            grav_pot_i_plus2 = self.get_local_gravit_pot(i + 2 * self.resolution_i, j, k)
        else:
            grav_pot_i_plus2 = point_i_plus2.get_grav_pot()
        
        #
        point_j_minus2 = self.get_grid_point(i, j - 2 * self.resolution_j, k)
        if point_j_minus2.get_grav_pot() == np.pi:
            grav_pot_j_minus2 = self.get_local_gravit_pot(i, j - 2 * self.resolution_j, k)
        else:
            grav_pot_j_minus2 = point_j_minus2.get_grav_pot()
        #
        point_j_plus2 = self.get_grid_point(i, j + 2 * self.resolution_j, k)
        if point_j_plus2.get_grav_pot() == np.pi:
            grav_pot_j_plus2 = self.get_local_gravit_pot(i, j + 2 * self.resolution_j, k)
        else:
            grav_pot_j_plus2 = point_j_plus2.get_grav_pot()
        
        #
        point_k_minus2 = self.get_grid_point(i, j, k - 2 * self.resolution_k)
        if point_k_minus2.get_grav_pot() == np.pi:
            grav_pot_k_minus2 = self.get_local_gravit_pot(i, j, k - 2 * self.resolution_k)
        else:
            grav_pot_k_minus2 = point_k_minus2.get_grav_pot()
        #
        point_k_plus2 = self.get_grid_point(i, j, k + 2 * self.resolution_k)
        if point_k_plus2.get_grav_pot() == np.pi:
            grav_pot_k_plus2 = self.get_local_gravit_pot(i, j, k + 2 * self.resolution_k)
        else:
            grav_pot_k_plus2 = point_k_plus2.get_grav_pot()
        

        # Now calculate the cross-terms for the derivatives:
        # Start with i, j:

        point_i_plus1_j_plus1 = self.get_grid_point(i + self.resolution_i, j + self.resolution_j, k)
        point_i_minus1_j_minus1 = self.get_grid_point(i - self.resolution_i, j - self.resolution_j, k)
        if point_i_plus1_j_plus1.get_grav_pot() == np.pi:
            grav_pot_i_plus1_j_plus1 = self.get_local_gravit_pot(
                i + self.resolution_i, j + self.resolution_j, k)
        else:
            grav_pot_i_plus1_j_plus1 = point_i_plus1_j_plus1.get_grav_pot()
        if point_i_minus1_j_minus1.get_grav_pot() == np.pi:
            grav_pot_i_minus1_j_minus1 = self.get_local_gravit_pot(
                i - self.resolution_i, j - self.resolution_j, k)
        else:
            grav_pot_i_minus1_j_minus1 = point_i_minus1_j_minus1.get_grav_pot()
        #
        point_i_plus1_j_minus1 = self.get_grid_point(i + self.resolution_i, j - self.resolution_j, k)
        point_i_minus1_j_plus1 = self.get_grid_point(i - self.resolution_i, j + self.resolution_j, k)
        if point_i_plus1_j_minus1.get_grav_pot() == np.pi:
            grav_pot_i_plus1_j_minus1 = self.get_local_gravit_pot(i + self.resolution_i, j - self.resolution_j, k)
        else:
            grav_pot_i_plus1_j_minus1 = point_i_plus1_j_minus1.get_grav_pot()
        if point_i_minus1_j_plus1.get_grav_pot() == np.pi:
            grav_pot_i_minus1_j_plus1 = self.get_local_gravit_pot(i - self.resolution_i, j + self.resolution_j, k)
        else:
            grav_pot_i_minus1_j_plus1 = point_i_minus1_j_plus1.get_grav_pot()
        

        # Now, for i, k:
        point_i_plus1_k_plus1 = self.get_grid_point(i + self.resolution_i, j, k + self.resolution_k)
        point_i_minus1_k_minus1 = self.get_grid_point(i - self.resolution_i, j, k - self.resolution_k)
        if point_i_plus1_k_plus1.get_grav_pot() == np.pi:
            grav_pot_i_plus1_k_plus1 = self.get_local_gravit_pot(i + self.resolution_i, j, k + self.resolution_k)
        else:
            grav_pot_i_plus1_k_plus1 = point_i_plus1_k_plus1.get_grav_pot()
        if point_i_minus1_k_minus1.get_grav_pot() == np.pi:
            grav_pot_i_minus1_k_minus1 = self.get_local_gravit_pot(i - self.resolution_i, j, k - self.resolution_k)
        else:
            grav_pot_i_minus1_k_minus1 = point_i_minus1_k_minus1.get_grav_pot()

        #
        point_i_plus1_k_minus1 = self.get_grid_point(i + self.resolution_i, j, k - self.resolution_k)
        point_i_minus1_k_plus1 = self.get_grid_point(i - self.resolution_i, j, k + self.resolution_k)
        if point_i_plus1_k_minus1.get_grav_pot() == np.pi:
            grav_pot_i_plus1_k_minus1 = self.get_local_gravit_pot(i + self.resolution_i, j, k - self.resolution_k)
        else:
            grav_pot_i_plus1_k_minus1 = point_i_plus1_k_minus1.get_grav_pot()
        if point_i_minus1_k_plus1.get_grav_pot() == np.pi:
            grav_pot_i_minus1_k_plus1 = self.get_local_gravit_pot(i - self.resolution_i, j, k + self.resolution_k)
        else:
            grav_pot_i_minus1_k_plus1 = point_i_minus1_k_plus1.get_grav_pot()
        
        # Finally, for j, k:
        point_j_plus1_k_plus1 = self.get_grid_point(i, j + self.resolution_j, k + self.resolution_k)
        point_j_minus1_k_minus1 = self.get_grid_point(i, j - self.resolution_j, k - self.resolution_k)
        if point_j_plus1_k_plus1.get_grav_pot() == np.pi:
            grav_pot_j_plus1_k_plus1 = self.get_local_gravit_pot(i, j + self.resolution_j, k + self.resolution_k)
        else:
            grav_pot_j_plus1_k_plus1 = point_j_plus1_k_plus1.get_grav_pot()
        if point_j_minus1_k_minus1.get_grav_pot() == np.pi:
            grav_pot_j_minus1_k_minus1 = self.get_local_gravit_pot(i, j - self.resolution_j, k - self.resolution_k)
        else:
            grav_pot_j_minus1_k_minus1 = point_j_minus1_k_minus1.get_grav_pot()
        
        #
        point_j_plus1_k_minus1 = self.get_grid_point(i, j + self.resolution_j, k - self.resolution_k)
        point_j_minus1_k_plus1 = self.get_grid_point(i, j - self.resolution_j, k + self.resolution_k)
        if point_j_plus1_k_minus1.get_grav_pot() == np.pi:
            grav_pot_j_plus1_k_minus1 = self.get_local_gravit_pot(i, j + self.resolution_j, k - self.resolution_k)
        else:
            grav_pot_j_plus1_k_minus1 = point_j_plus1_k_minus1.get_grav_pot()
        if point_j_minus1_k_plus1.get_grav_pot() == np.pi:
            grav_pot_j_minus1_k_plus1 = self.get_local_gravit_pot(i, j - self.resolution_j, k + self.resolution_k)
        else:
            grav_pot_j_minus1_k_plus1 = point_j_minus1_k_plus1.get_grav_pot()
        
        # Now, we can calculate the stress tensor components:
        # The diagonal components:
        stress_tensor[0,0] = -(grav_pot_i_minus2 + grav_pot_i_plus2 - 2*local_grav_pot) / (self.resolution_i**2)
        stress_tensor[1,1] = -(grav_pot_j_minus2 + grav_pot_j_plus2 - 2*local_grav_pot) / (self.resolution_j**2)
        stress_tensor[2,2] = -(grav_pot_k_minus2 + grav_pot_k_plus2 - 2*local_grav_pot) / (self.resolution_k**2)

        # The off-diagonal components:
        stress_tensor[0, 1] = (grav_pot_i_plus1_j_plus1 + grav_pot_i_minus1_j_minus1 -\
                              grav_pot_i_plus1_j_minus1 - grav_pot_i_minus1_j_plus1) / (self.resolution_i * self.resolution_j)
        
        stress_tensor[0, 2] = (grav_pot_i_plus1_k_plus1 + grav_pot_i_minus1_k_minus1 -\
                              grav_pot_i_plus1_k_minus1 - grav_pot_i_minus1_k_plus1) / (self.resolution_i * self.resolution_k)
        
        stress_tensor[1, 2] = (grav_pot_j_plus1_k_plus1 + grav_pot_j_minus1_k_minus1 -\
                              grav_pot_j_plus1_k_minus1 - grav_pot_j_minus1_k_plus1) / (self.resolution_j * self.resolution_k)
        
        # Now, we need to make the tensor symmetric:
        stress_tensor[1,0] = stress_tensor[0,1]
        stress_tensor[2,0] = stress_tensor[0,2]
        stress_tensor[2,1] = stress_tensor[1,2]

        # We can now return:
        return stress_tensor
    #

    def classify_LSS(self, i, j, k, lamb_threshold=0.):
        """
        Classify the point based on the shear-stress tensor's eigenvectors:
        - 3 eig vects > lamb_threshold: knot
        - 2 eig vects > lamb_threshold: filament
        - 1 eig vect > lamb_threshold: sheet
        - 0 eig vects > lamb_threshold: void
        """
        #point = self.get_grid_point(i, j, k)
        tensor = self.get_local_stress_tensor(i, j, k)

        # Calculate the eigenvalues and eigenvectors of the tensor:
        eigvals, _ = np.linalg.eig(tensor)
        # Sort the eigenvalues and eigenvectors:
        #sorted_indices = np.argsort(eigvals)[::-1]  # Sort in descending
        #eigvals = eigvals[sorted_indices]

        num_lambdas_over_threshold = np.sum(eigvals >= lamb_threshold)
        
        if num_lambdas_over_threshold == 3:
            classification = 'knot'
        elif num_lambdas_over_threshold == 2:
            classification = 'filament'
        elif num_lambdas_over_threshold == 1:
            classification = 'sheet'
        else:
            classification = 'void'
        
        # Now, we can define the classification of the point:
        grid_point = self.get_grid_point(i, j, k)
        grid_point.define_classification(classification)
        return None
    #

    def classify_all_points(self, lamb_threshold=0.):
        """
        Classify all points in the grid based on the shear-stress tensor's eigenvectors.
        """
        for idx_i in trange(2, self.num_i-2):
            #for idx_j in range(2, self.num_j-2):
            for idx_j in range(32, 33):
                for idx_k in range(2, self.num_k-2):
                    point = self.tensor[idx_i, idx_j, idx_k]
                    self.classify_LSS(point.get_i(), point.get_j(), point.get_k(), lamb_threshold)
        return None
    
    def get_all_grav_pots(
            self,
            # i_min=None, i_max=None,
            # j_min=None, j_max=None,
            # k_min=None, k_max=None
    ):
        """
        Set the gravitational potential for all grid points.
        The function uses get_local_gravit_pot and puts the result into
        the GridPoint attribute '.grav_pot'.

        i_min, etc. are all indices of limits (NOT the actual i, j, k coordinates).
        """
        
        # We want the index to iterate over all possible grid points:
        # if i_min < self.i_min or i_max > self.i_max or \
        #     j_min < self.j_min or j_max > self.j_max or \
        #     k_min < self.k_min or k_max > self.k_max:
        #     raise IndexError("Grid point out of bounds for gravitational potential calculation")
        # # Now, we can iterate over the grid points and set the gravitational potential:
        
        # for idx_i in trange(i_min, i_max+1):
        #     #for idx_j in range(j_min, j_max+1):#####################################################
        #     for idx_j in range(2,3):#####################################################
        #         for idx_k in range(k_min, k_max+1):
        #             point = self.tensor[idx_i, idx_j, idx_k]
        #             grav_pot = self.get_local_gravit_pot(point.get_i(), point.get_j(), point.get_k())
        #             point.change_grav_pot(grav_pot)
        # We want the index to iterate over all possible grid points:
        
        for idx_i in trange(self.num_i):
            #for idx_j in range(j_min, j_max+1):#####################################################
            for idx_j in range(30,35):#####################################################
                for idx_k in range(self.num_k):
                    point = self.tensor[idx_i, idx_j, idx_k]
                    grav_pot = self.get_local_gravit_pot(point.get_i(), point.get_j(), point.get_k())
                    point.change_grav_pot(grav_pot)
        
        return None