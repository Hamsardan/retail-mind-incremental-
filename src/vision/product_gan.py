"""Small GAN for one product category."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMAGE_SIZE = (64, 64)
NOISE_SIZE = 64


def build_generator():
    return keras.Sequential([
        keras.Input(shape=(NOISE_SIZE,)),
        layers.Dense(8 * 8 * 64, activation="relu"),
        layers.Reshape((8, 8, 64)),
        layers.Conv2DTranspose(64, 4, strides=2, padding="same", activation="relu"),
        layers.Conv2DTranspose(32, 4, strides=2, padding="same", activation="relu"),
        layers.Conv2DTranspose(3, 4, strides=2, padding="same", activation="tanh"),
    ], name="product_generator")


def build_discriminator():
    return keras.Sequential([
        keras.Input(shape=(*IMAGE_SIZE, 3)),
        layers.Conv2D(32, 4, strides=2, padding="same"),
        layers.LeakyReLU(),
        layers.Conv2D(64, 4, strides=2, padding="same"),
        layers.LeakyReLU(),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(1),
    ], name="product_discriminator")


def train_gan(generator, discriminator, dataset, epochs):
    loss = keras.losses.BinaryCrossentropy(from_logits=True)
    generator_optimizer = keras.optimizers.Adam(0.0002, beta_1=0.5)
    discriminator_optimizer = keras.optimizers.Adam(0.0002, beta_1=0.5)

    @tf.function
    def train_batch(images):
        real_images = images / 127.5 - 1.0
        noise = tf.random.normal((tf.shape(images)[0], NOISE_SIZE))
        with tf.GradientTape() as generator_tape, tf.GradientTape() as discriminator_tape:
            fake_images = generator(noise, training=True)
            real_scores = discriminator(real_images, training=True)
            fake_scores = discriminator(fake_images, training=True)
            generator_loss = loss(tf.ones_like(fake_scores), fake_scores)
            discriminator_loss = (
                loss(tf.ones_like(real_scores), real_scores)
                + loss(tf.zeros_like(fake_scores), fake_scores)
            ) / 2

        generator_weights = generator.trainable_variables
        discriminator_weights = discriminator.trainable_variables
        generator_gradients = generator_tape.gradient(generator_loss, generator_weights)
        discriminator_gradients = discriminator_tape.gradient(discriminator_loss, discriminator_weights)
        generator_optimizer.apply_gradients(zip(generator_gradients, generator_weights))
        discriminator_optimizer.apply_gradients(zip(discriminator_gradients, discriminator_weights))
        return generator_loss, discriminator_loss

    for epoch in range(epochs):
        generator_mean = keras.metrics.Mean()
        discriminator_mean = keras.metrics.Mean()
        for images, _ in dataset:
            generator_loss, discriminator_loss = train_batch(images)
            generator_mean.update_state(generator_loss)
            discriminator_mean.update_state(discriminator_loss)
        print(f"Epoch {epoch + 1}/{epochs}: G={generator_mean.result():.3f}, D={discriminator_mean.result():.3f}")


def generate_images(generator, count):
    noise = tf.random.normal((count, NOISE_SIZE))
    images = generator(noise, training=False)
    return tf.cast(tf.clip_by_value((images + 1) * 127.5, 0, 255), tf.uint8)
