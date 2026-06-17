# Project 5: AI Decision Intelligence Layer

Production-grade Retrieval-Augmented Generation layer over Projects 1–4.

## Purpose

Project 5 adds a data-engineering-focused AI decision layer on top of the existing platform:

- Project 1: real-time streaming events and user features
- Project 2: batch lakehouse and medallion analytics data
- Project 3: warehouse facts, dimensions, marts, and reporting layer
- Project 4: ML anomaly detection outputs, drift signals, and model metadata

The system will transform structured and semi-structured platform data into retrieval-ready documents, embed them, store them in a vector index, retrieve relevant context, and use an LLM only after retrieval for grounded decision support.

## Current checkpoint

Checkpoint 1 creates the repository skeleton, Python package layout, docs/scripts/sql/config directories, virtual environment, and baseline import test.
