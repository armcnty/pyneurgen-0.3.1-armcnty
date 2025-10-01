#!/usr/bin/env python
#
#   Copyright (C) 2008  Don Smiley  ds@sidorof.com

#   This program is free software: you can redistribute it and/or modify
#   it under the terms of the GNU General Public License as published by
#   the Free Software Foundation, either version 3 of the License, or
#   (at your option) any later version.

#   This program is distributed in the hope that it will be useful,
#   but WITHOUT ANY WARRANTY; without even the implied warranty of
#   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#   GNU General Public License for more details.

#   You should have received a copy of the GNU General Public License
#   along with this program.  If not, see <http://www.gnu.org/licenses/>

#   See the LICENSE file included in this archive
#

"""
This sample program shows a use of grammatical evolution to search 
Keras architectures for models that classify the MNIST handwritten 
digits dataset. The evolutionary process drives the fitness value 
towards zero.

Grammar by: Dr. Andy McIntyre
Original date: Oct 31, 2023
"""

from pyneurgen.grammatical_evolution import GrammaticalEvolution
from pyneurgen.fitness import FitnessElites, FitnessTournament
from pyneurgen.fitness import ReplacementTournament, MAX, MIN, CENTER
import shutil, os
from datetime import datetime

bnf =   """
<expr>              ::= <layer> <sep> | <layer> <sep> <layer> <sep> | <layer> <sep> <dropout> <sep>
<layer>             ::= <dense> | <conv> | <maxpool> | <dropout> | <layer> <sep> <layer>
<sep>               ::= ,
<dense>             ::= layers.Dense(<int-p2>,activation="<act>")
<conv>              ::= layers.Conv2D(<int-p2>,kernel_size=(<int-pair>),activation="<act>")
<maxpool>           ::= layers.MaxPooling2D(pool_size=(<int-pair>))
<dropout>           ::= layers.Dropout(0.<int-const><int-const>)
<act>               ::= relu | tanh | selu | elu | sigmoid
<int-pair>          ::= 2,2 | 3,3 | 4,4 | 6,6 | 8,8 | 16,16
<int-const>         ::= <int-const><int-const> | 1 | 2 | 3 | 4 | 5 | 6 |
                        7 | 8 | 9 | 0
<int-p2>            ::= 4 | 8 | 16 | 32 | 64 | 128
<S>                 ::=
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

n_samples = 250

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = x_train[0:n_samples,:]; y_train = y_train[0:n_samples]
x_test = x_test[0:n_samples,:]; y_test = y_test[0:n_samples]
input_shape = (28, 28, 1); num_classes = 10
x_train = x_train.astype("float32") / 255
x_test = x_test.astype("float32") / 255
x_train = np.expand_dims(x_train, -1)
x_test = np.expand_dims(x_test, -1)
print(x_train.shape[0], "train samples")
print(x_test.shape[0], "test samples")
y_train = keras.utils.to_categorical(y_train, num_classes)
y_test = keras.utils.to_categorical(y_test, num_classes)

model = keras.Sequential(
    [
        keras.Input(shape=input_shape),
        <expr>
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ]
)
batch_size = 64
epochs = 5
model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs, validation_split=0.05, verbose=0)
score = model.evaluate(x_test, y_test, verbose=0)
print("Test loss:", score[0])
print("Test accuracy:", score[1])
fitness = 1.0-score[1]
self.set_bnf_variable('<fitness>', fitness)
"""

ges = GrammaticalEvolution()

ges.set_bnf(bnf)
ges.set_genotype_length(start_gene_length=20,
                        max_gene_length=50)
ges.set_population_size(10)
ges.set_wrap(True)

ges.set_max_generations(30)
ges.set_fitness_type(MIN, .01)
ges.set_max_program_length(1500)
ges.set_timeouts(20, 1200)
ges.set_fitness_fail(100.0)

ges.set_mutation_rate(.025)
ges.set_fitness_selections(
    FitnessElites(ges.fitness_list, .05),
    FitnessTournament(ges.fitness_list, tournament_size=2))
ges.set_max_fitness_rate(.5)

ges.set_crossover_rate(.2)
ges.set_children_per_crossover(2)
ges.set_mutation_type('m')
ges.set_max_fitness_rate(.25)

ges.set_replacement_selections(
        ReplacementTournament(ges.fitness_list, tournament_size=3))

ges.set_maintain_history(True)
ges.create_genotypes()
print( ges.run() )
print( ges.fitness_list.sorted() )
print("\n")

gene = ges.population[ges.fitness_list.best_member()]
print( gene.get_program() )
print( gene.get_fitness() )

del ges 
now = datetime.now()
now=now.strftime("%d.%m.%Y-%H.%M.%S")
path=os.getcwd()
os.chdir(path)
shutil.move('pyneurgen.log', now+'.log')
